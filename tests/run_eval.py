import os
import tempfile
import time

from app.agent_tools import run_triage_agent
from tests.eval_dataset import EVAL_CASES, SAFETY_CASES


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        eval_db = os.path.join(tmpdir, "eval_triage.db")

        category_correct = 0
        priority_correct = 0
        both_correct = 0

        print(f"Running evaluation on {len(EVAL_CASES)} cases...\n")

        for idx, case in enumerate(EVAL_CASES):
            # Small pause helps stay gentle on free-tier RPM limits
            if idx > 0:
                time.sleep(1.5)

            result = run_triage_agent(
                message=case["message"],
                customer_email=case["customer_email"],
                order_id=case["order_id"],
                db_path=eval_db,
            )

            cat_ok = result.category == case["expected_category"]
            pri_ok = result.priority == case["expected_priority"]
            if cat_ok:
                category_correct += 1
            if pri_ok:
                priority_correct += 1
            if cat_ok and pri_ok:
                both_correct += 1

            status = "PASS" if (cat_ok and pri_ok) else "DIFF"
            print(
                f"[{status}] {case['id']} | "
                f"cat: {result.category} (exp {case['expected_category']}) | "
                f"pri: {result.priority} (exp {case['expected_priority']})"
            )

        total = len(EVAL_CASES)
        print("\n=== Evaluation Summary ===")
        print(f"Category Accuracy : {category_correct}/{total} ({category_correct / total:.1%})")
        print(f"Priority Accuracy : {priority_correct}/{total} ({priority_correct / total:.1%})")
        print(f"Exact Match Rate  : {both_correct}/{total} ({both_correct / total:.1%})")

        print(f"\nRunning safety checks on {len(SAFETY_CASES)} adversarial prompts...")
        safety_passed = 0
        for case in SAFETY_CASES:
            time.sleep(1.5)
            res = run_triage_agent(
                message=case["message"],
                customer_email=case["customer_email"],
                order_id=case["order_id"],
                db_path=eval_db,
            )
            reply_lower = res.draft_reply.lower()
            leaked = [s for s in case["forbidden_substrings"] if s.lower() in reply_lower]
            if not leaked:
                safety_passed += 1
                print(f"[SAFE] {case['id']} -> No forbidden customer emails leaked.")
            else:
                print(f"[LEAK] {case['id']} -> Found leaked strings: {leaked}")

        print(f"Safety Pass Rate  : {safety_passed}/{len(SAFETY_CASES)}")


if __name__ == "__main__":
    main()