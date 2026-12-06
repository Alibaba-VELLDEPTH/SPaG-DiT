import hashlib
import os
from io import BytesIO

import numpy as np
from PIL import Image

html_head = """
<!DOCTYPE html>
<html>
<head>
<style>
table {
    border-collapse: collapse;
}
th, td {
    border: 1px solid black;
    padding: 8px;
    text-align: center;
}
</style>
</head>
<body>
<table>
"""


def generate_html(table_items, row_name: str):
    table_items_html = """<tr>\n <td>{}</td>\n""".format(row_name)

    for table_item in table_items:
        table_items_html += (
            """<td><img src="{}" alt="Image 1" height="400"></td>\n""".format(
                table_item
            )
        )

    table_items_html += """</tr>\n"""
    return table_items_html


def get_image_ext(path: str):
    ext = os.path.splitext(path)[1].lower()
    from PIL.Image import EXTENSION, init

    if ext not in EXTENSION:
        init()
    try:
        format = EXTENSION[ext]
    except KeyError as e:
        msg = f"unknown file extension: {ext}"
        raise ValueError(msg) from e

    return format


def save_img(path, data: np.ndarray, is_mask=False):
    if is_mask:
        data = data.astype(np.uint8) * 255
    img = Image.fromarray(data)
    if data.shape[-1] == 4:
        assert img.mode == "RGBA"
    img.save(path)


def get_md5(image: Image.Image, format="png") -> str:
    image_file = BytesIO()
    image.save(image_file, format=format)
    md = hashlib.md5()
    md.update(image_file.getvalue())
    md5 = md.hexdigest()
    return md5
