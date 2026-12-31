"""Local CLI. Only the client reads paths. Chat sees inline bytes."""

import argparse, base64
from pathlib import Path
from chat import respond


def message(prompt, image=None, audio=None):
    body = [{"type": "text", "text": prompt}]
    for kind, path in [("image", image), ("audio", audio)]:
        if not path:
            continue
        if Path(path).stat().st_size > 1350000:
            raise ValueError("File too large")
        raw = Path(path).read_bytes()
        data = base64.b64encode(raw).decode()
        if kind == "image":
            fmt = "png" if raw.startswith(b"\x89PNG") else "jpeg"
            body.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/{fmt};base64," + data},
                }
            )
        else:
            body.append(
                {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
            )
    return {"role": "user", "content": body}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--image")
    parser.add_argument("--audio")
    args = parser.parse_args()
    print(respond([message(args.prompt, args.image, args.audio)])[0])
