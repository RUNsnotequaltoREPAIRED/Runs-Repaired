import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/74d8c0808be09f18737eb2bab7bca570d071c87e.p', 'rb'))

if isinstance(data, dict) and data.get('shape') is not None:
    shape = data['shape']
    if isinstance(shape, (list, tuple)):
        fixed_shape = []
        for e in shape:
            if e is None:
                fixed_shape.append(None)
            else:
                if isinstance(e, np.ndarray):
                    e = e.item()
                fixed_shape.append(int(e))
        data['shape'] = tuple(fixed_shape)

tensorflow.keras.layers.InputSpec(**data)