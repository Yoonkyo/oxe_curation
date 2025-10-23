"""
tf.data.Dataset based dataloader for the BridgeData format, meaning
TFRecords with one trajectory per example. See the BridgeDataset class
below for more details.

Written by Kevin Black (kvablack@berkeley.edu).
"""

from typing import List, Union
import tensorflow as tf
import os
from tqdm import tqdm
import imageio

def write_video(video_path, frames, fps=30):
    writer = imageio.get_writer(video_path, fps=fps)
    for frame in frames:
        writer.append_data(frame)
    writer.close()

def safe_decode_image(image, image_size=(256, 256), dtype=tf.uint8):
    assert image.dtype == tf.string, print(image.dtype)
    if tf.strings.length(image) == 0:
        return tf.zeros((*image_size, 3), dtype=dtype)
    return tf.io.decode_image(image, expand_animations=False, channels=3, dtype=dtype)

def get_dtype_from_key(key):
    if 'mask' in key:
        return tf.bool
    elif 'image' in key:
        return tf.uint8
    elif ('timestep' in key) or ('index' == key):
        return tf.int32
    elif ('dataset_name' in key) or ('language' in key):
        return tf.string
    else:
        return tf.float32

class CustomRetrievalDataset:
    """
    Args:
        data_paths: List of paths to the data files. If a list of list of paths
            is provided, the data will be sampled from each sub-list according
            to "sample_weights".
        batch_size: Batch size.
    """

    def __init__(
        self,
        data_paths: List[Union[str, List[str]]],
        batch_size: int = 256,
        load_keys=[],
        decode_imgs=False,
        num_parallel_calls=tf.data.AUTOTUNE,
        num_parallel_reads=tf.data.AUTOTUNE,
        **kwargs,
    ):
        self.num_parallel_calls = num_parallel_calls
        self.num_parallel_reads = num_parallel_reads
        
        if isinstance(data_paths[0], str):
            data_paths = [data_paths]
        self.decode_imgs = decode_imgs
        print("\n==> Loading keys", load_keys, f"from {data_paths}")

        self.PROTO_TYPE_SPEC = {
            k: get_dtype_from_key(k) for k in load_keys
        }

        # construct a dataset for each sub-list of paths
        datasets = []
        for sub_data_paths in data_paths:
            if 'subopt' in sub_data_paths[0]:
                print(sub_data_paths)
                self.PROTO_TYPE_SPEC['is_suboptimal'] = tf.bool
            else:
                if 'subopt' in self.PROTO_TYPE_SPEC:
                    # remove is_suboptimal if it exists
                    del self.PROTO_TYPE_SPEC['is_suboptimal']
            datasets.append(self._construct_tf_dataset(sub_data_paths))

        dataset = datasets[0]
        for i in range(1, len(datasets)):
            dataset = dataset.concatenate(datasets[i])        

        dataset = dataset.batch(
            batch_size,
            num_parallel_calls=self.num_parallel_calls,
            drop_remainder=False,
            deterministic=True,
        )

        self.tf_dataset = dataset

    def _construct_tf_dataset(self, paths: List[str]) -> tf.data.Dataset:
        """
        Constructs a tf.data.Dataset from a list of paths.
        The dataset yields a dictionary of tensors for each transition.
        """

        # dataset = tf.data.Dataset.from_tensor_slices(paths)

        # yields raw serialized examples
        dataset = tf.data.TFRecordDataset(paths, num_parallel_reads=self.num_parallel_reads)

        # yields trajectories
        dataset = dataset.map(self._decode_example, num_parallel_calls=self.num_parallel_calls)

        return dataset

    def _decode_example(self, example_proto):
        # decode the example proto according to PROTO_TYPE_SPEC
        features = {
            key: tf.io.FixedLenFeature([], tf.string)
            for key in self.PROTO_TYPE_SPEC.keys()
        }
        parsed_features = tf.io.parse_single_example(example_proto, features)
        parsed_tensors = {}
        for key, dtype in self.PROTO_TYPE_SPEC.items():
            if (key in ['observation/image_primary', 'observation/image_wrist']):
                if self.decode_imgs:
                    parsed_tensors[key] = safe_decode_image(parsed_features[key])
                else:
                    parsed_tensors[key] = parsed_features[key]
            else:
                parsed_tensors[key] = tf.io.parse_tensor(parsed_features[key], dtype)
    
        return {
            key: value for key, value in parsed_tensors.items()
        }

    def iterator(self):
        return self.tf_dataset.prefetch(tf.data.AUTOTUNE).as_numpy_iterator()

if __name__ == "__main__":
    tf.config.set_visible_devices([], "GPU")

    file_name = 'franka_pouch'
    path = f'{file_name}.tfrecord'
    
    save_dir = f'reformatted/{file_name}/'
    
    # dataset = tf.data.TFRecordDataset(path, num_parallel_reads=tf.data.AUTOTUNE)
    # for raw_record in dataset.take(1):
    #     example = tf.train.Example()
    #     example.ParseFromString(raw_record.numpy())
    #     # print(example)
    #     all_dataset_keys = list(example.features.feature.keys())
    # print(all_dataset_keys)
    # exit(0)

    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    prior_data = CustomRetrievalDataset(
            [path],
            batch_size=64,
            load_keys=['observation/image_primary', 'dataset_name', 'index', 'task/language_instruction', 'observation/timestep'],
            decode_imgs=False,
            num_parallel_calls=1,
            num_parallel_reads=1
        )

    os.makedirs(save_dir, exist_ok=True)
    prior_data_iter  = prior_data.iterator()
    cur_traj_idx = -1
    total_traj_id = -1
    video = []

    trajidx2images = {}
    trajidx2lang = {}
    counter = 0
    # iterate through the dataset and collect images for each trajectory index
    while True:
        try:
            prior_batch = next(prior_data_iter)
        except StopIteration:
            break

        for i, idx in enumerate(prior_batch['index']):
            if idx in trajidx2images:
                trajidx2images[idx].append((prior_batch['observation/timestep'][i], prior_batch['observation/image_primary'][i]))
            else:
                trajidx2images[idx] = [(prior_batch['observation/timestep'][i], prior_batch['observation/image_primary'][i])]
            trajidx2lang[idx] = prior_batch['task/language_instruction'][i].decode('utf-8')
        counter += 1

        if counter % 1000 == 0:
            print(f"Processed {counter} batches, {len(trajidx2images)} trajectories found so far.") 

    for traj_idx in tqdm(trajidx2images):
        # sort images in each trajectory by timestep
        images = sorted(trajidx2images[traj_idx], key=lambda x: x[0])
        images = [safe_decode_image(tf.constant(img, dtype=tf.string)).numpy() for _, img in images]
        print('writing video for', traj_idx, len(images), trajidx2lang[traj_idx])
        print()
        
        save_path = os.path.join(save_dir, f'traj_{traj_idx}')
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, 'instruction.txt'), 'w') as f:
            f.write(trajidx2lang[traj_idx])

        for frame_idx, img in enumerate(images):
            imageio.imwrite(os.path.join(save_path, f'frame_{frame_idx:04d}.png'), img)
        

            


            

            
