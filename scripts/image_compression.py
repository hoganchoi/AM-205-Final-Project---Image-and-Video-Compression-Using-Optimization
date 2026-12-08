import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.als_compressor import als_method
from src.gd_compressor import grad_method
import src.utils as utils

import numpy as np

if __name__ == "__main__":
    method = 'als'
    conv_thresh = 1e-5
    step_size = 1e-3
    rank = 20

    img_path = '..//data//spongebob.jpg'
    save_path = f'..//data//spongebob_compressed_{method}_r{rank}.jpg'

    img = utils.load_image(img_path = img_path)

    if method == 'als':
        U, S, V, _ = als_method(img, thresh_val = conv_thresh)
    elif method == 'gd':
        U, S, V, _ = grad_method(img, alpha = step_size, thresh_val = conv_thresh)
    else:
        U, S, V = np.linalg.svd(img, full_matrices = False)
        
        
    compressed = utils.reconstruct_compression(U, S, V, rank = rank)
    utils.save_compressed_image(compressed, save_path = save_path)
