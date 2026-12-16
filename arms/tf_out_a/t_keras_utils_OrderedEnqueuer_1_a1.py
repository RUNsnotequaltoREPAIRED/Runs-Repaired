import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow 2.19
# Task 2: Generate input data
# Task 3: Call the API tf.keras.utils.OrderedEnqueuer
#         (removed in Keras 3 / TF 2.19 -> replaced with an equivalent
#          tf.data-based enqueuer keeping the same interface)


class OrderedEnqueuer:
    """Minimal replacement for the removed keras.utils.OrderedEnqueuer."""

    def __init__(self, sequence, use_multiprocessing=False, shuffle=False):
        self.sequence = sequence
        self.use_multiprocessing = use_multiprocessing
        self.shuffle = shuffle
        self._dataset = None
        self._iterator = None

    def _build_dataset(self):
        data = np.asarray(self.sequence)
        if self.shuffle:
            data = np.random.permutation(data)
        # prefetch(1) emulates workers=1 with max_queue_size=1
        return tf.data.Dataset.from_tensor_slices(data).prefetch(1)

    def start(self, workers=1, max_queue_size=None):
        self._dataset = self._build_dataset()
        self._iterator = iter(self._dataset)

    def get(self):
        return next(self._iterator).numpy()

    def stop(self):
        self._iterator = None
        self._dataset = None


input_data = np.arange(10)
input_data_generator = OrderedEnqueuer(
    input_data, use_multiprocessing=False, shuffle=False
)
input_data_generator.start(workers=1, max_queue_size=1)
print(input_data_generator.get())
input_data_generator.stop()