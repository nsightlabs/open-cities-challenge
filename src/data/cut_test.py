import os
import glob
import argparse
import rasterio
import numpy as np

from .cut_train import sample, generate_samples, save_raster, save_other


def main(images_dir, masks_dir, dst_dir, image_type, size=1024):
    
    size = (size, size)
    if image_type == 'GEOTIFF':
        ext = '.tif'
    elif image_type == 'PNG':
        ext = '.png'
    # collect images file paths
    image_paths = sorted(glob.glob(os.path.join(images_dir, f"*{ext}")))
    mask_paths = sorted(glob.glob(os.path.join(masks_dir, f"*{ext}")))

    # prepare output dirs
    dst_image_dir = os.path.join(dst_dir, "images")
    dst_mask_dir = os.path.join(dst_dir, "masks")
    os.makedirs(dst_image_dir, exist_ok=True)
    os.makedirs(dst_mask_dir, exist_ok=True)

    print(f"Generating masks with size {size}...")

    i = 0
    for image_path, mask_path in zip(image_paths, mask_paths):

        # check thak image and mask names the same
        assert os.path.basename(image_path) == os.path.basename(mask_path)

        if image_type == "GEOTIFF":
            image_src = rasterio.open(image_path)
            mask_src = rasterio.open(mask_path)
            
            assert image_src.height == mask_src.height
            assert image_src.width == mask_src.width
        elif image_type == "PNG":
            import cv2
            image_src = cv2.imread(image_path)
            mask_src = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            assert image_src.shape[:2] == mask_src.shape[:2]
            

        name = mask_path.split("/")[-1][:-4]  # remove extension
        for image_data, mask_data in zip(generate_samples(image_src, image_type, *size), generate_samples(mask_src, image_type, *size)):
            if image_type == "GEOTIFF":
                image, image_profile = image_data
                mask, mask_profile = mask_data
                image = image[:3]  # take only 3 RGB channels
            elif image_type == "PNG":
                image = image_data
                mask = mask_data
            
            if image.sum() > 100:  # prevent empty (only nodata) images and masks
                i += 1
                dst_name = "{}_{}{}".format(name, str(i).zfill(5), ext)
                dst_image_path = os.path.join(dst_image_dir, dst_name)
                dst_mask_path = os.path.join(dst_mask_dir, dst_name)

                # print(f"Saving: {dst_image_path}")
                if image_type == "GEOTIFF":
                    save_raster(dst_image_path, image, **image_profile)
                elif image_type == "PNG":
                    save_other(dst_image_path, image)
                    
                # print(f"Saving: {dst_mask_path}")
                if image_type == "GEOTIFF":
                    save_raster(dst_mask_path, mask, NBITS=1, **mask_profile)
                elif image_type == "PNG":
                    save_other(dst_mask_path, mask)
                
                # print()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", type=str, required=True)
    parser.add_argument("--masks_dir", type=str, required=True)
    parser.add_argument("--dst_dir", type=str, required=True)
    parser.add_argument("--sample_size", type=int, default=1024)
    parser.add_argument("--image_type", type=str, default="GEOTIFF")
    args = parser.parse_args()
    
    main(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        dst_dir=args.dst_dir,
        image_type=args.image_type,
        size=args.sample_size,
    )
