import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from lib.main import TeHOR

def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--exp_dir', '--exp-dir', type=str, required=True, dest='exp_dir')
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    TeHOR(exp_dir=args.exp_dir).run()

if __name__ == "__main__":
    main()