import geopandas as gpd
import shutil

import numpy as np
from osmnx.features import features_from_bbox
import matplotlib.pyplot as plt
import json
from rasterio.plot import show
import pandas as pd
from shapely import wkt
from dotenv import load_dotenv
import os
from sentinelhub import SHConfig, SentinelHubRequest, DataCollection, MimeType, \
    BBox, CRS, MosaickingOrder
import rasterio
import tifffile
import torch
from PIL import Image

# Passthrough Functions for Sentinel API to download images
# multiplying pixels by 3.5 makes the image brighter
EVAL_IRB = """
    //VERSION=3
    function setup() {
        return {
            input: [{bands: ["B08", "B04", "B02"]}],
            output: {bands: 3
            }
        };
    }
    function evaluatePixel(sample) {
        return [sample.B08 * 3.5, sample.B04 * 3.5, sample.B02 * 3.5];
    }
"""
EVAL_GREY = """
    //VERSION=3
    function setup() {
        return {
            input: [{bands: ["B04"]}],
            output: {bands: 1
            }
        };
    }

    function evaluatePixel(sample) {
        return [sample.B04 * 3.5];
    }
"""
EVAL_RGB = """
    //VERSION=3
    function setup() {
        return {
            input: [{bands: ["B04", "B03", "B02"]}],
            output: {bands: 3
            }
        };
    }

    function evaluatePixel(sample) {
        return [sample.B04 * 3.5, sample.B03 * 3.5, sample.B02 * 3.5];
    }
"""


def osm_data(coords, name):
    bbox = (coords["north"], coords["south"], coords["east"], coords["west"])
    data = features_from_bbox(bbox=bbox, tags={"building": True})

    buildings = data[data["building"] != "no"][["name", "geometry", "building"]]
    buildings.to_csv(f"osm-data/csv/{name}_buildings.csv")

    return buildings


def sentinel_data(bbox, name, config):
    sh_bbox = (bbox["west"], bbox["south"], bbox["east"], bbox["north"])
    city_bbox = BBox(bbox=sh_bbox, crs=CRS.WGS84)
    size = (1200, 800)
    timeframe = ("2023-04-01", "2023-08-02")

    grey_req = SentinelHubRequest(
        evalscript=EVAL_GREY,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=DataCollection.SENTINEL2_L2A,
                time_interval=timeframe,
                maxcc=0.2,
                mosaicking_order=MosaickingOrder.LEAST_CC
            )
        ],
        data_folder="sentinel2-data/greyscale",
        responses=[
            SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=city_bbox,
        size=size,
        config=config,
    )

    IRB_req = SentinelHubRequest(
        evalscript=EVAL_IRB,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=DataCollection.SENTINEL2_L2A,
                time_interval=timeframe,
                maxcc=0.2,
                mosaicking_order=MosaickingOrder.LEAST_CC
            )
        ],
        data_folder="sentinel2-data/irb/",
        responses=[
            SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=city_bbox,
        size=size,
        config=config,
    )

    RGB_req = SentinelHubRequest(
        evalscript=EVAL_RGB,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=DataCollection.SENTINEL2_L2A,
                time_interval=timeframe,
                maxcc=0.2,
                mosaicking_order=MosaickingOrder.LEAST_CC
            )
        ],
        data_folder="sentinel2-data/rgb/",
        responses=[
            SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=city_bbox,
        size=size,
        config=config
    )

    IRB_req.get_data(data_filter=[0], save_data=True)
    grey_req.get_data(data_filter=[0], save_data=True)
    RGB_req.get_data(data_filter=[0], save_data=True)

    _store_file(name, IRB_req.data_folder)
    _store_file(name, grey_req.data_folder)
    _store_file(name, RGB_req.data_folder)


def _store_file(name, folder):
    for dirname, _, filenames in os.walk(folder):
        for filename in filenames:
            if filename == "response.tiff":
                old_path = f"{dirname}/{filename}"
                new_path = f"{folder}/{name}.tiff"
                if os.path.exists(new_path):
                    os.remove(new_path)
                os.rename(old_path, new_path)
                shutil.rmtree(dirname)


def create_osm_image(cities):
    for city in cities:
        buildings = pd.read_csv(f"osm-data/csv/{city}_buildings.csv")
        buildings["geometry"] = buildings["geometry"].apply(wkt.loads)
        buildings = gpd.GeoDataFrame(buildings, geometry="geometry", crs=4326)
        _, ax = plt.subplots(figsize=(18, 12))
        buildings.plot(ax=ax, color="blue", markersize=0)
        plt.axis("off")
        plt.savefig(fname=f"osm-data/{city}_buildings.png", format="png",
                    bbox_inches='tight')
        plt.show()


def save_as_png(cities, types):
    for t in types:
        for city in cities:
            buildings = pd.read_csv(f"osm-data/csv/{city}_buildings.csv")
            buildings["geometry"] = buildings["geometry"].apply(wkt.loads)
            buildings = gpd.GeoDataFrame(buildings, geometry="geometry",
                                         crs=4326)

            src = rasterio.open(f"sentinel2-data/{t}/{city}.tiff")
            extent = [src.bounds[0], src.bounds[2], src.bounds[1],
                      src.bounds[3]]

            _, ax = plt.subplots(figsize=(18, 12))
            if t == "greyscale":
                ax = rasterio.plot.show(src, extent=extent, ax=ax, cmap="grey")
            else:
                ax = rasterio.plot.show(src, extent=extent, ax=ax)
            buildings.plot(ax=ax, color="blue", markersize=0, alpha=0)
            plt.axis("off")
            plt.savefig(fname=f"sentinel2-data/{t}/{city}.png", format="png",
                        bbox_inches='tight')


def highlight_buildings(cities):
    for city in cities:
        buildings = pd.read_csv(f"osm-data/csv/{city}_buildings.csv")
        buildings["geometry"] = buildings["geometry"].apply(wkt.loads)
        buildings = gpd.GeoDataFrame(buildings, geometry="geometry", crs=4326)

        src = rasterio.open(f"sentinel2-data/greyscale/{city}.tiff")
        extent = [src.bounds[0], src.bounds[2], src.bounds[1], src.bounds[3]]

        _, ax = plt.subplots(figsize=(18, 12))
        ax = rasterio.plot.show(src, extent=extent, ax=ax, cmap="grey")
        buildings.plot(ax=ax, color="blue", markersize=0)
        plt.axis("off")
        plt.savefig(fname=f"overlapping/{city}_overlapping.png", format="png",
                    bbox_inches='tight')
        plt.show()


def download_training_data(cities, band_variations):
    load_dotenv()
    # Load Sentinel Hub Credentials
    config = SHConfig()
    config.sh_client_id = os.getenv("sh-client")
    config.sh_client_secret = os.getenv("sh-secret")

    i = 1
    print("Start downloading training data")
    for name, bounding_box in cities.items():
        sentinel_data(bounding_box, name, config)
        osm_data(bounding_box, name)
        print(f"Download {name} data successful ({i}, {len(cities)})")
        i += 1
    # Convert Sentinel (RGB, Greyscale, IRB) tiff image to png
    save_as_png(cities, band_variations)
    # Create png of Open Street Map Data
    create_osm_image(cities.keys())
    # Create overlapping png
    highlight_buildings(cities.keys())


def slice_images(image, patch_size, step_size):
    width, height = image.size
    patches = []
    # get segments with overlap
    for y in range(0, height - patch_size + 1, step_size):
        for x in range(0, width - patch_size + 1, step_size):
            patch = np.asarray(
                image.crop((x, y, x + patch_size, y + patch_size)))
            patch_array = np.asarray(patch)
            patches.append(patch_array)
    return patches


def count_building_pixels(image_path):
    image = Image.open(image_path)
    pixels = np.array(image)

    building_pixels = np.sum(np.any(pixels != [255, 255, 255],
                                    axis=-1))  # count pixel which are not white

    return building_pixels


def compare_similarities(img1_path, img2_path):
    img1 = Image.open(img1_path)
    img2 = Image.open(img2_path)

    pairs = zip(img1.getdata(), img2.getdata())
    # for RGB images
    dif = sum(abs(c1 - c2) for p1, p2 in pairs for c1, c2 in zip(p1, p2))

    ncomponents = img1.size[0] * img1.size[1] * 3
    similarity = (dif / 255.0 * 100) / ncomponents

    return similarity
