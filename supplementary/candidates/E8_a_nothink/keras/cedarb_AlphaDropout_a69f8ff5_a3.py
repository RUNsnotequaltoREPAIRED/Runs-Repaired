import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a69f8ff566ee46c556d8a790dc86539f92be28bb.p', 'rb'))

# Sanitize arguments: convert numpy types to native Python types
if isinstance(data, dict):
    for key, value in list(data.items()):
        if isinstance(value, np.generic):
            data[key] = value.item()
        elif isinstance(value, np.ndarray):
            if key == 'noise_shape':
                data[key] = [int(v) for v in value.flatten()]
            else:
                data[key] = value.tolist()
        elif key == 'noise_shape' and isinstance(value, (list, tuple)):
            data[key] = [int(v) if isinstance(v, np.generic) else v for v in value]

tensorflow.keras.layers.AlphaDropout(**data)