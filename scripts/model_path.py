"""Print the local path of the pinned base-model snapshot (downloading it if needed)."""

from huggingface_hub import snapshot_download

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

if __name__ == "__main__":
    print(snapshot_download(BASE_MODEL, revision=BASE_REVISION))
