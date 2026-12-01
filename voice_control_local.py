"""Preview streaming voice plans locally, without ROS or robot actions."""

import argparse
import base64
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
from os import getenv
from pathlib import Path
from time import monotonic


API_KEY = ""  # Optional local override. Leave blank before committing.


def listen(mic, socket, infer):
    import audioop

    def send(kind, **fields):
        socket.send(json.dumps({"type": kind, **fields}))

    def receive(timeout):
        event = json.loads(socket.recv(timeout=timeout))
        if event["type"] == "error":
            raise RuntimeError(event["error"]["message"])
        return event

    # Detect the end of speech locally.
    send("session.update", session={
        "type": "transcription",
        "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": "gpt-live-transcribe"},
            "turn_detection": None,
        }},
    })
    # Wait up to 10 seconds for session.updated.
    deadline = monotonic() + 10
    while receive(max(0, deadline - monotonic()))["type"] != "session.updated":
        if monotonic() >= deadline:
            raise TimeoutError("Transcription session setup timed out")

    rate = int(mic.samplerate)
    frames = rate // 20  # 50 ms per read.
    print("Calibrating microphone. Stay quiet for one second.", flush=True)
    noise = sum(audioop.rms(mic.read(frames)[0], 2) for _ in range(20)) / 20
    threshold = max(100, noise * 2)
    print("Listening. Speak a robot command. Ctrl+C exits.", flush=True)
    resampler = None

    with ThreadPoolExecutor(max_workers=1) as worker:
        while True:
            prefix = deque(maxlen=5)  # Save 250 ms to catch the first word.
            transcript = submitted = ""
            future = None
            silence = elapsed = 0
            committed = None
            while True:
                raw, overflowed = mic.read(frames)
                if overflowed and committed is None:
                    # Drop turns with missing audio.
                    send("input_audio_buffer.clear")
                    if future is not None:
                        future.cancel()
                        try:
                            future.result()
                        except Exception:
                            pass
                    break
                if committed is None:
                    voiced = audioop.rms(raw, 2) > threshold
                    # Convert mic audio to 24 kHz without gaps.
                    pcm, resampler = audioop.ratecv(raw, 2, 1, rate, 24000, resampler)
                    if voiced or elapsed:
                        if not elapsed:
                            pcm = b"".join(prefix) + pcm
                        elapsed += 1
                        silence = 0 if voiced else silence + 1
                        send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode("ascii"))
                    else:
                        prefix.append(pcm)

                # Check for transcripts without waiting.
                final = None
                while True:
                    try:
                        event = receive(0)
                    except TimeoutError:
                        break
                    kind = event["type"]
                    if kind == "conversation.item.input_audio_transcription.delta" and elapsed:
                        transcript += event["delta"]
                        print(f"Partial: {transcript}", flush=True)
                    elif kind == "conversation.item.input_audio_transcription.failed":
                        raise RuntimeError("Realtime transcription failed")
                    elif kind == "conversation.item.input_audio_transcription.completed" and committed is not None:
                        final = event["transcript"].strip()
                        break

                if final is not None:
                    # Reuse the draft if the final text matches.
                    if future is not None and final != submitted and not future.done():
                        future.cancel()
                        try:
                            future.result()
                        except Exception:
                            pass
                    if final:
                        print(f"Final transcript: {final}", flush=True)
                        if final == submitted:
                            try:
                                plan = future.result()
                            except Exception:
                                plan = infer(final)
                        else:
                            plan = infer(final)
                        print(f"Final plan:\n{plan}\n", flush=True)
                    # Drop audio captured during final planning.
                    if mic.read_available:
                        mic.read(mic.read_available)
                    break

                if committed is not None:
                    if monotonic() - committed > 8:
                        raise TimeoutError("Final transcript timed out")
                    continue

                # Draft in the background, one request at a time.
                partial = transcript.strip()
                if len(partial.split()) >= 2 and partial != submitted and (future is None or future.done()):
                    submitted = partial

                    def draft(text):
                        last_display = float("-inf")

                        def show_current(response):
                            nonlocal last_display
                            now = monotonic()
                            if now - last_display >= 0.2:
                                print(f"Current draft for {text!r}: {response!r}", flush=True)
                                last_display = now

                        try:
                            plan = infer(text, show_current)
                        except Exception as error:
                            print(f"Draft failed: {error}", flush=True)
                            raise
                        print(f"Draft for {text!r}:\n{plan}", flush=True)
                        return plan

                    future = worker.submit(draft, partial)

                # Wait longer after unfinished phrases.
                last_word = partial.lower().rstrip(".,!?").split()[-1:]
                incomplete = not last_word or last_word[0] in {"and", "or", "then", "the", "to", "in", "at"}
                # Count 50 ms chunks and cap the turn at 30 seconds.
                if silence >= (30 if incomplete else 16) or elapsed >= 600:
                    send("input_audio_buffer.commit")
                    committed = monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="Microphone name or device index")
    args = parser.parse_args()

    import sounddevice as sd
    from openai import OpenAI
    from websockets.sync.client import connect

    device = int(args.device) if args.device and args.device.isdecimal() else args.device
    config_dir = Path(__file__).resolve().parent / "Config"
    config = json.loads((config_dir / "config.json").read_text(encoding="utf-8"))
    # Use the same plan format as the robot.
    rules = (config_dir / "Prompts" / "Infer.json").read_text(encoding="utf-8")
    prompt = "You are a voice request interpreter. Use the following configuration:\n" + rules
    api_key = API_KEY.strip() or getenv("OPENAI_API_KEY") or getpass("OpenAI API key: ").strip()
    if not api_key:
        parser.error("An OpenAI API key is required.")
    with OpenAI(api_key=api_key, timeout=10, max_retries=0) as client:
        def infer(text, show_current=None):
            options = dict(
                model=config["openai"]["model"],
                messages=[{"role": "system", "content": prompt}, {"role": "user", "content": text}],
                temperature=0,
                max_tokens=100,
            )
            if show_current is None:
                response = client.chat.completions.create(**options)
                return response.choices[0].message.content or ""

            response = ""
            with client.chat.completions.create(**options, stream=True) as chunks:
                for chunk in chunks:
                    if chunk.choices and chunk.choices[0].delta.content:
                        response += chunk.choices[0].delta.content
                        show_current(response)
            return response

        try:
            with connect(
                "wss://api.openai.com/v1/realtime?intent=transcription",
                additional_headers={"Authorization": f"Bearer {client.api_key}"},
                open_timeout=10,
            ) as socket, sd.RawInputStream(device=device, channels=1, dtype="int16") as mic:
                listen(mic, socket, infer)
        except KeyboardInterrupt:
            print("\nStopped listening.")


if __name__ == "__main__":
    main()
