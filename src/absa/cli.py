"""Command line interface: train, predict, info and serve."""
import argparse
import json

from .config import MODEL_PATH
from .data import generate_clauses
from .evaluate import build_report, write_report
from .models import load_bundle, save_bundle, train_and_select
from .pipeline import analyze_review, set_bundle


def cmd_train(args: argparse.Namespace) -> int:
    clauses = generate_clauses(n=args.n)
    bundle = train_and_select(clauses)
    save_bundle(bundle, MODEL_PATH)
    report = build_report(bundle)
    write_report(report)
    print(json.dumps({"selected": bundle["selected"], "metrics": bundle["metrics"]}, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    set_bundle(load_bundle(MODEL_PATH))
    result = analyze_review(args.text, explain=args.explain)
    print(json.dumps(result, indent=2))
    return 0


def cmd_info(_: argparse.Namespace) -> int:
    bundle = load_bundle(MODEL_PATH)
    print(json.dumps({"model_name": bundle["model_name"], "metrics": bundle["metrics"], "n_train": bundle["n_train"]}, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("absa.api:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="absa", description="Aspect-based sentiment NLP pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train and compare sentiment classifiers")
    p_train.add_argument("--n", type=int, default=1800)
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="analyze one review")
    p_pred.add_argument("text")
    p_pred.add_argument("--explain", action="store_true")
    p_pred.set_defaults(func=cmd_predict)

    p_info = sub.add_parser("info", help="show model metadata")
    p_info.set_defaults(func=cmd_info)

    p_serve = sub.add_parser("serve", help="start the FastAPI service")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
