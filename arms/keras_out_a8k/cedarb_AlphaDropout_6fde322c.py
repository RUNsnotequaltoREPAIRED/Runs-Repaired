import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/6fde322c2ad64f8f89f765ad6f1b10be802d3198.p', 'rb'))

kwargs = {}

if isinstance(data, dict):
    # rate: must be a scalar float in [0, 1]
    rate = data.get('rate', 0.5)
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.5
    rate = min(max(rate, 0.0), 1.0)
    kwargs['rate'] = rate

    # noise_shape: pass through if present
    if 'noise_shape' in data:
        kwargs['noise_shape'] = data['noise_shape']

    # seed: must be an int or None
    if 'seed' in data:
        seed = data['seed']
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            seed = None
        kwargs['seed'] = seed

    # name: only valid as a string
    if isinstance(data.get('name'), str):
        kwargs['name'] = data['name']

tensorflow.keras.layers.AlphaDropout(**kwargs)