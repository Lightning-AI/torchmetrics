.. customcarditem::
   :header: Transformations
   :image: https://pl-flash-data.s3.amazonaws.com/assets/thumbnails/graph_classification.svg
   :tags: Wrappers

.. include:: ../links.rst

###############
Transformations
###############

Transformations allow for modifications to the input a metric receives by wrapping its `pred` and `target` arguments.
Transformations can be implemented by either subclassing the ``MetricInputTransformer`` base class and overriding the ``.transform_pred()`` and/or ``transform_target()`` functions, or by supplying a lambda function via the ``LambdaInputTransformer``.
A ``BinaryTargetTransformer`` which casts target labels to 0/1 given a threshold is provided for convenience.

For variable-length sequences, wrap a metric or a collection in ``MaskedMetric`` and pass a boolean
``mask`` with each batch. A mask derived from sequence lengths keeps valid targets even when they have
the same value as padding. Selected tokens are pooled across sequences, so each valid token has equal
weight when computing a mean. For class scores, put the class dimension last, after the masked dimensions.

Module Interface
________________

.. autoclass:: torchmetrics.wrappers.MetricInputTransformer

.. autoclass:: torchmetrics.wrappers.LambdaInputTransformer

.. autoclass:: torchmetrics.wrappers.BinaryTargetTransformer

.. autoclass:: torchmetrics.wrappers.MaskedMetric
