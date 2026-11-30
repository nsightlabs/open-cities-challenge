python -m src.data.cut_test \
    --images_dir data/processed/test/$TILE_TYPE/ \
    --masks_dir data/predictions/stage1/$TILE_TYPE/ \
    --dst_dir data/processed/stage2/ \
    --sample_size $TILE_SIZE \
    --image_type $IMAGE_TYPE