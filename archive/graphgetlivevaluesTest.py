import argparse

import model.GraphAgent as ga


def main():
    parser = argparse.ArgumentParser(description="Print what _get_live_values() sends to the LLM for a workspace.")
    parser.add_argument("--workspace-id", default="chamchuri_01")
    args = parser.parse_args()

    if not ga.GRAPH_DB:
        print("Neo4j is not connected — aborting.")
        return

    live_values = ga._get_live_values(args.workspace_id)

    if not live_values:
        print(f"No live values found for workspace_id='{args.workspace_id}' (empty result).")
        return

    print(live_values)
    print(f"\n--- length: {len(live_values)} chars | {ga.llm.get_num_tokens(live_values)} tokens ---")


if __name__ == "__main__":
    main()
