import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/74d8c0808be09f18737eb2bab7bca570d071c87e.p', 'rb'))

if 'shape' in data and data['shape'] is not None:
    new_shape = []
    for e in data['shape']:
        if isinstance(e, tuple):
            for sub in e:
                new_shape.append(sub)
        else:
            new_shape.append(e)
    data['shape'] = tuple(new_shape)

tensorflow.keras.layers.InputSpec(**data)