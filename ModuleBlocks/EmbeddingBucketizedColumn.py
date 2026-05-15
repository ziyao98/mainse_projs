from __future__ import absolute_import
from __future__ import division
from __future__ import print_function


import collections
import math
import numpy as np

from tensorflow.contrib.layers.python.layers.feature_column import _FeatureColumn, _RealValuedColumn, \
    _LazyBuilderByColumnsToTensor, _DeepEmbeddingLookupArguments
from tensorflow.contrib.layers.python.ops import bucketization_op
from tensorflow.python.feature_column import feature_column as fc_core
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import sparse_tensor as sparse_tensor_py
from tensorflow.python.framework import tensor_shape
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import init_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.ops import parsing_ops
from tensorflow.python.ops import resource_variable_ops
from tensorflow.python.ops import variables
from tensorflow.python.ops.random_ops import random_normal
from tensorflow.contrib.layers.python.ops import sparse_ops


class _EmbeddingBucketizedColumn(_FeatureColumn,
                                 fc_core._DenseColumn,  # pylint: disable=protected-access
                                 collections.namedtuple("_EmbeddingBucketizedColumn",
                                                        ["source_column",
                                                                    "boundaries",
                                                                    "embedding_dimension",
                                                                    "shared_name",
                                                                    "max_norm",
                                                                    "trainable",
                                                                    "initializer",
                                                                    "is_local",
                                                                    "add_random"])):
    """Represents a bucketization transformation also known as binning.

    Instances of this class are immutable. Values in `source_column` will be
    bucketized based on `boundaries`.
    For example, if the inputs are:
        boundaries = [0, 10, 100]
        source_column = [[-5], [150], [10], [0], [4], [19]]

    then the bucketized feature will be:
        output = [[0], [3], [2], [1], [1], [2]]

    Attributes:
      source_column: A _RealValuedColumn defining dense column.
      boundaries: A list or tuple of floats specifying the boundaries. It has to
        be sorted. [a, b, c] defines following buckets: (-inf., a), [a, b),
        [b, c), [c, inf.)
      embedding_dimension: An integer specifying dimension of the embedding.
      shared_name: (Optional). A string specifying the name of shared
        embedding weights. This will be needed if you want to reference the shared
        embedding separately from the generated `_EmbeddingBucketizedColumn`.
    Raises:
      ValueError: if 'boundaries' is empty or not sorted.
    """

    def __new__(cls,
                source_column,
                boundaries,
                embedding_dimension,
                shared_name,
                max_norm,
                trainable,
                initializer,
                is_local,
                add_random):
        if not isinstance(source_column, _RealValuedColumn):
            raise TypeError("source_column must be an instance of _RealValuedColumn. "
                            "source_column: {}".format(source_column))

        if source_column.dimension is None:
            raise ValueError("source_column must have a defined dimension. "
                             "source_column: {}".format(source_column))

        if (not isinstance(boundaries, list) and not isinstance(boundaries, tuple)) or not boundaries:
            raise ValueError("boundaries must be a non-empty list or tuple. "
                             "boundaries: {}".format(boundaries))

        # We allow bucket boundaries to be monotonically increasing
        # (ie a[i+1] >= a[i]). When two bucket boundaries are the same, we
        # de-duplicate.
        sanitized_boundaries = []
        for i in range(len(boundaries) - 1):
            if boundaries[i] == boundaries[i + 1]:
                continue
            elif boundaries[i] < boundaries[i + 1]:
                sanitized_boundaries.append(boundaries[i])
            else:
                raise ValueError("boundaries must be a sorted list. "
                                 "boundaries: {}".format(boundaries))
        sanitized_boundaries.append(boundaries[len(boundaries) - 1])
        return super(_EmbeddingBucketizedColumn, cls).__new__(cls,
                                                              source_column,
                                                              tuple(sanitized_boundaries),
                                                              embedding_dimension,
                                                              shared_name,
                                                              max_norm,
                                                              trainable,
                                                              initializer,
                                                              is_local,
                                                              add_random)

    @property
    def name(self):
        return "{}_embedding_bucketized".format(self.source_column.name)

    @property
    def length(self):
        """Returns total number of buckets."""
        return len(self.boundaries) + 1

    @property
    def config(self):
        return self.source_column.config

    @property
    def key(self):
        """Returns a string which will be used as a key when we do sorting."""
        return "{}".format(self)

    def _deep_embedding_lookup_arguments(self, input_tensor):
        if self.initializer is None:
            stddev = 1 / math.sqrt(self.length)
            initializer = init_ops.truncated_normal_initializer(mean=0.0, stddev=stddev)
        else:
            initializer = self.initializer
        if not self.is_local:
            return _DeepEmbeddingLookupArguments(input_tensor=self.to_sparse_tensor(input_tensor),
                                                 weight_tensor=None,
                                                 vocab_size=self.length,
                                                 dimension=self.embedding_dimension,
                                                 initializer=initializer,
                                                 combiner=None,
                                                 shared_embedding_name=self.shared_name,
                                                 hash_key=None,
                                                 max_norm=self.max_norm,
                                                 trainable=self.trainable)
        else:
            return _DeepEmbeddingLookupArguments(input_tensor=self.to_sparse_tensor(input_tensor),
                                                 weight_tensor=None,
                                                 vocab_size=self.length,
                                                 dimension=self.embedding_dimension,
                                                 initializer=initializer,
                                                 combiner=None,
                                                 shared_embedding_name=self.shared_name,
                                                 hash_key=None,
                                                 max_norm=self.max_norm,
                                                 trainable=self.trainable)

    def to_sparse_tensor(self, input_tensor):
        dimension = self.source_column.dimension
        batch_size = array_ops.shape(input_tensor, name="shape")[0]

        if len(input_tensor.get_shape()) > 2:
            return sparse_ops.dense_to_sparse_tensor(input_tensor, ignore_value=-2 ** 31)

        if dimension > 1:
            i1 = array_ops.reshape(array_ops.tile(array_ops.expand_dims(math_ops.range(0, batch_size), 1, name="expand_dims"),
                                                  [1, dimension],
                                                  name="tile"),
                                   [-1],
                                   name="reshape")
            i2 = array_ops.tile(math_ops.range(0, dimension), [batch_size], name="tile")
            bucket_indices = array_ops.reshape(input_tensor, [-1], name="reshape") + self.length * i2
        else:
            i1 = math_ops.range(0, batch_size)
            i2 = array_ops.zeros([batch_size], dtype=dtypes.int32, name="zeros")
            bucket_indices = array_ops.reshape(input_tensor, [-1], name="reshape")

        indices = math_ops.to_int64(array_ops.transpose(array_ops.stack((i1, i2))))
        shape = math_ops.to_int64(array_ops.stack([batch_size, dimension]))
        sparse_id_values = sparse_tensor_py.SparseTensor(indices, bucket_indices, shape)

        return sparse_id_values


    def _wide_embedding_lookup_arguments(self, input_tensor):
        raise ValueError("Column {} is not supported in linear models. "
                         "Please use sparse_column.".format(self))

    def _transform_feature(self, inputs):
        if not self.add_random:
            return bucketization_op.bucketize(inputs.get(self.source_column),
                                              boundaries=list(self.boundaries),
                                              name="bucketize")
        else:
            rawts = inputs.get(self.source_column)
            tbn = np.asarray(self.boundaries[1:])
            if len(tbn) > 30:
                noise = tbn[10:-10].std() / 10.
                rndts = rawts + random_normal(array_ops.shape(rawts), 0, noise)
                return bucketization_op.bucketize(rndts,
                                                  boundaries=list(self.boundaries),
                                                  name="bucketize")
            else:
                return bucketization_op.bucketize(rawts,
                                                  boundaries=list(self.boundaries),
                                                  name="bucketize")

    def insert_transformed_feature(self, columns_to_tensors):
        columns_to_tensors[self] = self._transform_feature(_LazyBuilderByColumnsToTensor(columns_to_tensors))

    @property
    def _parse_example_spec(self):
        return self.config

    @property
    def _num_buckets(self):
        return self.length * self.source_column.dimension

    @property
    def _variable_shape(self):
        return tensor_shape.TensorShape(
            [self.length * self.source_column.dimension])

    def _get_dense_tensor(self, inputs, weight_collections=None, trainable=None):
        return self._to_dnn_input_layer(
            inputs.get(self), weight_collections, trainable)


def get_emb_bucketized_column(source_column,
                              boundaries,
                              embedding_dimension,
                              shared_name=None,
                              max_norm=None,
                              trainable=True,
                              initializer=None,
                              is_local=False,
                              add_random=False):
    retv = _EmbeddingBucketizedColumn(source_column,
                                      boundaries,
                                      embedding_dimension,
                                      shared_name,
                                      max_norm=max_norm,
                                      trainable=trainable,
                                      initializer=initializer,
                                      is_local=is_local,
                                      add_random=add_random)
    return retv