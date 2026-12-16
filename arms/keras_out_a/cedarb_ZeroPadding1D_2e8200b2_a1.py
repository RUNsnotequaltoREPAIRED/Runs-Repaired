import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))

if 'padding' in data:
    p = data['padding']
    if isinstance(p, (int, np.integer, float)):
        v = int(abs(int(p)))
        data['padding'] = (v, v)
    elif isinstance(p, (list, tuple, np.ndarray)):
        vals = [int(abs(int(v))) for v in p]
        if len(vals) == 1:
            vals = [vals[0], vals[0]]
        data['padding'] = (vals[0], vals[1])
    else:
        data['padding'] = (0, 0)

tensorflow.keras.layers.ZeroPadding1D(**data)