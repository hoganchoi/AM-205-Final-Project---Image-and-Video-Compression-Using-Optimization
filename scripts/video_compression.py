import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.als_compressor import als_method
from src.gd_compressor import grad_method
import src.utils as utils

import numpy as np

if __name__ == "__main__":
    method = 'als'
    conv_thresh = 1e-2
    step_size = 1e-3
    rank = 50
    num_frames = 100
    warm = True

    video_path = '..//data//vtest.avi'
    save_path = f'..//data//video_compressed_{method}_r{rank}.avi'

    frames = utils.load_frames(video_path, num_frames)

    compressed_frames = []
    prev = None

    for frame in frames:
        starts = prev if warm else None

        if method == 'als':
            U, S, V, prev = als_method(frame, thresh_val = conv_thresh, rank = rank, starts = starts)
        elif method == 'gd':
            U, S, V, prev = grad_method(frame, alpha = step_size, thresh_val = conv_thresh, rank = rank, starts = starts)
        else:
            U, S, V = np.linalg.svd(frame, full_matrices = False)

        compressed = utils.reconstruct_compression(U, S, V, rank = rank)
        compressed_frames.append(compressed)

    utils.save_frames(np.array(compressed_frames), save_path = save_path)
