import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bim_rag.ingest.pipeline import run_pipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Prepare IFC data for evaluation")
    parser.add_argument("files", nargs="+", help=".ifc and/or .xlsx files to process")
    parser.add_argument("--workspace-id",  default="eval_workspace",
                        help="Workspace ID used for Neo4j node tagging")
    parser.add_argument("--workspace-dir", default=None,
                        help="Output directory (default: Data/<workspace-id>)")
    args = parser.parse_args()

    workspace_dir = args.workspace_dir or str(Path("Data") / args.workspace_id)
    print("Starting pipeline — workspace: %s" % (args.workspace_id,))

    summary = run_pipeline(args.files, args.workspace_id, workspace_dir)

    print("\nDone")
    print(f"  Elements indexed : {summary['elements']}")
    print(f"  Excel fused      : {summary['fused']}")
    print(f"  Vector store     : {summary['vector_path']}")
    print(f"\nNext step:")
    print(f"  python scripts/evaluate_agents.py --vector-path {summary['vector_path']} --workspace-id {args.workspace_id}")
    print(f"  python ../evaluation/eval.py --vector-path {summary['vector_path']} --workspace-id {args.workspace_id}")


if __name__ == "__main__":
    main()
