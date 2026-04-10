import subprocess
import sys

def main():
    user_id = None
    if len(sys.argv) > 1:
        try:
            user_id = int(sys.argv[1])
        except ValueError:
            print("⚠ 警告：用户ID参数无效，将以测试模式运行")

    if user_id:
        dialog_process = subprocess.Popen(
            ["python3", "mode1_dialogue.py", str(user_id)],
        )
    else:
        dialog_process = subprocess.Popen(
            ["python3", "mode1_dialogue.py"],
        )

    dialog_process.wait()

if __name__ == "__main__":
    main()