.. customcarditem::
   :header: Mean-Average-Precision (mAP)
   :image: https://pl-flash-data.s3.amazonaws.com/assets/thumbnails/object_detection.svg
   :tags: Detection

.. include:: ../links.rst

############################
Mean-Average-Precision (mAP)
############################

Both interfaces use the same float64 IoU and recall threshold defaults as ``pycocotools``.

Module Interface
________________

.. autoclass:: torchmetrics.detection.mean_ap.MeanAveragePrecision
    :exclude-members: update, compute

Functional Interface
____________________

.. autofunction:: torchmetrics.functional.detection.mean_average_precision
