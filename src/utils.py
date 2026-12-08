import numpy as np
import cv2

def load_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img / img.max()
    return img

def reconstruct_compression(U, S, V, rank):
    rec = (U[:, :rank] * S[:rank]) @ V[:rank, :]
    rec = rec * 255.0
    rec = np.clip(rec, 0, 255).astype(np.uint8)
    return rec

def save_compressed_image(comp_img, save_path):
    cv2.imwrite(save_path, comp_img)

def load_frames(path, n_frames):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < n_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) / 255.0)
    cap.release()
    return frames

def save_frames(frames, save_path, fps = 10):
    frames = np.asarray(frames)
    if frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)

    h, w = frames[0].shape

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")  
    writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h), isColor = True)
    if not writer.isOpened():
        raise IOError(f"Could not open video writer for {save_path}")

    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()