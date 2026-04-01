import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import grader as _root_grader

exercise_dir = os.path.dirname(os.path.abspath(__file__))
submission   = sys.argv[1] if len(sys.argv) > 1 else os.path.join(exercise_dir, "submission.py")
sys.argv     = [sys.argv[0], exercise_dir, submission]
_root_grader.main()
