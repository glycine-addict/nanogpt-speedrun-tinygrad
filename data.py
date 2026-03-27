"""Download and load FineWeb10B tokenized dataset."""
import os, sys, glob
import numpy as np

def download(num_chunks=103):
    """Download FineWeb10B GPT-2 tokenized shards from HuggingFace."""
    from huggingface_hub import hf_hub_download
    local_dir = os.path.join(os.path.dirname(__file__), "fineweb10B")
    def get(fname):
        if not os.path.exists(os.path.join(local_dir, fname)):
            hf_hub_download(repo_id="kjj0/fineweb10B-gpt2", filename=fname, repo_type="dataset", local_dir=local_dir)
    get("fineweb_val_%06d.bin" % 0)
    for i in range(1, num_chunks + 1):
        get("fineweb_train_%06d.bin" % i)

def load_tokens(pattern):
    """Load all .bin shards matching pattern into a single numpy array."""
    files = sorted(glob.glob(pattern))
    assert files, f"no files found for {pattern}"
    shards = []
    for f in files:
        with open(f, "rb") as fh:
            header = np.frombuffer(fh.read(256 * 4), dtype=np.int32)
            assert header[0] == 20240520, f"bad magic in {f}"
            tokens = np.frombuffer(fh.read(), dtype=np.uint16)
            assert len(tokens) == header[2]
            shards.append(tokens)
    return np.concatenate(shards)

if __name__ == "__main__":
    num = int(sys.argv[1]) if len(sys.argv) >= 2 else 103
    download(num)
    print(f"downloaded {num} training chunks + 1 validation chunk")
