python -m src.data.cut_test \
    --images_dir data/processed/test/stitched/ \
    --masks_dir data/predictions/stage2/stitched/ \
    --dst_dir data/processed/stage3/ \
    --sample_size $TILE_SIZE \
    --image_type $IMAGE_TYPE