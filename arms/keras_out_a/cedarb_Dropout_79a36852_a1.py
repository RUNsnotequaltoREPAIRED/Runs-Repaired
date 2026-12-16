import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3685230b751a9df7b769569c685fc70c415de.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (np.ndarray, list, tuple)):
        arr = np.asarray(rate, dtype=float).flatten()
        rate = float(arr[0]) if arr.size > 0 else 0.5
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.5
    data['rate'] = min(max(rate, 0.0), 1.0)

if 'seed' in data and data['seed'] is not None:
    seed = data['seed']
    if isinstance(seed, (np.ndarray, list, tuple)):
        arr = np.asarray(seed).flatten()
        seed = int(arr[0]) if arr.size > 0 else None
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = None
    data['seed'] = seed

tensorflow.keras.layers.Dropout(**data)