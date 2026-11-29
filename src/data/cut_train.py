import os
import glob
import json
import rasterio
import argparse
import numpy as np
import aeronet.dataset as ds
from rasterio import Affine


def sample(raster, y, x, height, width, image_type):
    """
    Read sample of of band to memory with specified:
        x, y - pixel coordinates of left top corner
        width, height - spatial dimension of sample in pixels
    Return: raster, profile
    """
    if image_type == "GEOTIFF":
        coord_x = raster.transform.c + x * raster.transform.a
        coord_y = raster.transform.f + y * raster.transform.e

        dst_crs = raster.crs
        dst_name = os.path.basename(raster.name)
        dst_nodata = raster.nodata if raster.nodata is not None else 0
        dst_transform = Affine(raster.transform.a, raster.transform.b, coord_x,
                            raster.transform.d, raster.transform.e, coord_y)

        dst_raster = raster.read(window=((y, y + height), (x, x + width)),
                                boundless=True, fill_value=dst_nodata)

        return dst_raster, dict(transform=dst_transform, crs=dst_crs, nodata=dst_nodata)
    elif image_type == "PNG":
        return raster[y:y+height, x:x+width]


def generate_samples(raster, image_type, width, height):
    """
    Yield `Sample`s with defined grid
    Args:
        width: dimension of sample in pixels and step along `X` axis
        height: dimension of sample in pixels and step along `Y` axis
    Returns:
        Generator object
    """
    if image_type == 'GEOTIFF':
        raster_height, raster_width = raster.height, raster.width
    elif image_type == 'PNG':
        raster_height, raster_width = raster.shape[:2]
        
    for x in range(0, raster_width, width):
        for y in range(0, raster_height, height):
            yield sample(raster, y, x, height, width, image_type)


def save_raster(path, raster, **profile):
    """Save raster on disk"""
    c, h, w = raster.shape
    _profile = dict(
        driver="GTiff",
        height=h,
        width=w,
        count=c,
        dtype=raster.dtype,
    )
    _profile.update(profile)

    with rasterio.open(path, "w", **_profile) as dst:
        dst.write(raster)
        
def save_other(path, image):
    import cv2
    cv2.imwrite(path, image)


def main(path_pattern, dst_dir, image_type="GEOTIFF", size=1024):

    size = (size, size)  # convert to tuple
    if image_type == 'GEOTIFF':
        ext = '.tif'
    elif image_type == 'PNG':
        ext = '.png'

    # collect imagery tif file paths
    tif_files = glob.glob(path_pattern, recursive=True)

    # collect corresponding masks tif file paths
    masks_files = []
    for tif_file_path in tif_files:
        base_dir = os.path.dirname(tif_file_path)
        masks_files.append(os.path.join(base_dir, f"mask{ext}"))

    print(f"Generating masks with size {size}...")
    dst_image_dir = os.path.join(dst_dir, "images")
    dst_mask_dir = os.path.join(dst_dir, "masks")
    os.makedirs(dst_image_dir, exist_ok=True)
    os.makedirs(dst_mask_dir, exist_ok=True)

    i = 0
    for tif_path, mask_path in zip(tif_files, masks_files):
        if image_type == "GEOTIFF":
            image_src = rasterio.open(tif_path)
            mask_src = rasterio.open(mask_path)
        elif image_type == "PNG":
            import cv2
            image_src = cv2.imread(tif_path)
            mask_src = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        city = tif_path.split("/")[-3]
        name = tif_path.split("/")[-2]
        for image_data, mask_data in zip(generate_samples(image_src, image_type, *size), generate_samples(mask_src, image_type, *size)):
            if image_type == "GEOTIFF":
                image, image_profile = image_data
                mask, mask_profile = mask_data
                image = image[:3]  # take only 3 RGB channels
            elif image_type == "PNG":
                image = image_data
                mask = mask_data
                
            if image.sum() > 100:  # prevent empty masks
                i += 1
                # dst_name = "{}_{}_{}.tif".format(city, name, str(i).zfill(5))
                dst_name = f"{name}{ext}"
                dst_image_path = os.path.join(dst_image_dir, dst_name)
                dst_mask_path = os.path.join(dst_mask_dir, dst_name)

                # print(f"Saving: {dst_image_path}")
                if image_type == "GEOTIFF":
                    save_raster(dst_image_path, image, **image_profile)
                elif image_type == "PNG":
                    save_other(dst_image_path, image)
                # print(f"Saving: {dst_mask_path}")
                if image_type == "GEOTIFF":
                    save_raster(dst_mask_path, mask, **mask_profile)
                elif image_type == "PNG":
                    save_other(dst_mask_path, mask)
                # print()


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_pattern", type=str, required=True)
    parser.add_argument("--dst_dir", type=str, required=True)
    parser.add_argument("--sample_size", type=int, default=1024)
    parser.add_argument("--image_type", type=str, default='GEOTIFF')
    args = parser.parse_args()
    
    main(path_pattern=args.path_pattern, dst_dir=args.dst_dir, size=args.sample_size, image_type=args.image_type)
