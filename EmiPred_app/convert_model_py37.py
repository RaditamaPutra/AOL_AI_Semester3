import pickle
from pathlib import Path


def main():
    base_dir = Path(__file__).parent
    input_path = base_dir / "RDM.pkl"
    output_path = base_dir / "RDM_py37.pkl"

    print(f"Loading model from: {input_path}")
    with open(input_path, "rb") as f:
        model = pickle.load(f)

    print("Re-saving model with pickle protocol=4 for Python 3.7 compatibility...")
    with open(output_path, "wb") as f:
        pickle.dump(model, f, protocol=4)

    print(f"Saved compatible model to: {output_path}")


if __name__ == "__main__":
    main()


