"""customai command: new, check, ask, chat, serve."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser

from . import __version__, provider
from .assistant import ConfigError, load, scaffold


def _load(path: str):
    try:
        return load(path)
    except ConfigError as error:
        print(f"customai: {error}", file=sys.stderr)
        raise SystemExit(1)


def cmd_new(args: argparse.Namespace) -> int:
    try:
        file = scaffold(args.folder, args.name or args.folder)
    except ConfigError as error:
        print(f"customai: {error}", file=sys.stderr)
        return 1
    print(f"created {file}")
    print("Next: edit the instructions, put your documents in the knowledge folder, then run")
    print(f"  customai chat {args.folder}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    assistant = _load(args.path)
    print(f"{assistant.name}: model {assistant.model} at {assistant.base_url}")
    print(f"{len(assistant.kb.sources())} documents, {len(assistant.kb.chunks)} passages")
    for source in assistant.kb.sources():
        print(f"  {source}")
    if assistant.kb.skipped:
        print(f"skipped (not text): {', '.join(assistant.kb.skipped)}")
    if assistant.api_key_env and not assistant.api_key:
        print(f"warning: the environment variable {assistant.api_key_env} is not set", file=sys.stderr)
    if args.ping:
        try:
            reply = provider.chat(assistant.base_url, assistant.model, [{"role": "user", "content": "Reply with the word ready."}], assistant.api_key, 0)
        except provider.ProviderError as error:
            print(f"customai: {error}", file=sys.stderr)
            return 1
        print(f"the model answered: {reply.strip()[:80]}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    assistant = _load(args.path)
    messages, sources = assistant.build_messages([{"role": "user", "content": args.question}])
    try:
        if args.json:
            answer = provider.chat(assistant.base_url, assistant.model, messages, assistant.api_key, assistant.temperature)
            print(json.dumps({"answer": answer, "sources": sorted({c.source for c in sources})}, ensure_ascii=False))
        else:
            for text in provider.stream_chat(assistant.base_url, assistant.model, messages, assistant.api_key, assistant.temperature):
                print(text, end="", flush=True)
            print()
            if sources:
                print(f"\nDocuments used: {', '.join(sorted({c.source for c in sources}))}", file=sys.stderr)
    except provider.ProviderError as error:
        print(f"customai: {error}", file=sys.stderr)
        return 1
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    assistant = _load(args.path)
    print(f"{assistant.name} (model {assistant.model}). Type your message; an empty line or Ctrl-D quits.\n")
    history: list[dict[str, str]] = []
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            return 0
        history.append({"role": "user", "content": question})
        messages, _ = assistant.build_messages(history)
        print(f"{assistant.name}> ", end="", flush=True)
        answer = ""
        try:
            for text in provider.stream_chat(assistant.base_url, assistant.model, messages, assistant.api_key, assistant.temperature):
                answer += text
                print(text, end="", flush=True)
        except provider.ProviderError as error:
            print(f"\ncustomai: {error}", file=sys.stderr)
            history.pop()
            continue
        print("\n")
        history.append({"role": "assistant", "content": answer})


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    assistant = _load(args.path)
    try:
        server = serve(assistant, args.host, args.port)
    except OSError as error:
        print(f"customai: cannot listen on {args.host}:{args.port} ({error.strerror})", file=sys.stderr)
        return 1
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"{assistant.name} is running at {url} (Ctrl-C to stop)")
    if args.host not in ("127.0.0.1", "localhost"):
        print("note: anyone who can reach this address can use the assistant and your API key", file=sys.stderr)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="customai", description="Your own AI assistant: your instructions, your documents, any model.")
    parser.add_argument("--version", action="version", version=f"customai {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("new", help="create a new assistant folder")
    p.add_argument("folder")
    p.add_argument("--name", help="the assistant's name (default: the folder name)")
    p.set_defaults(run=cmd_new)

    p = sub.add_parser("check", help="check the settings and list the documents")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--ping", action="store_true", help="also send one short request to the model")
    p.set_defaults(run=cmd_check)

    p = sub.add_parser("ask", help="ask one question and print the answer")
    p.add_argument("question")
    p.add_argument("--path", default=".", help="the assistant folder (default: here)")
    p.add_argument("--json", action="store_true", help="print the answer and sources as JSON")
    p.set_defaults(run=cmd_ask)

    p = sub.add_parser("chat", help="chat in the terminal")
    p.add_argument("path", nargs="?", default=".")
    p.set_defaults(run=cmd_chat)

    p = sub.add_parser("serve", help="chat in the browser")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--open", action="store_true", help="open the page in your browser")
    p.set_defaults(run=cmd_serve)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
