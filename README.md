# SLIC & Normalized Cut Segmentation

A Python script using **`scikit-image`**, **`Pillow`**, and **`Matplotlib`** to segment an image first into SLIC superpixels and then merge regions using a Region Adjacency Graph (RAG) with normalized cut.

## Features
- **SLIC Superpixel Generation:** Groups nearby pixels with similar color and spatial proximity using `segmentation.slic`.
- **Graph-Based Region Merging:** Builds a similarity RAG (`rag_mean_color`) and applies `graph.cut_normalized` to group regions.
- **Image Export & Side-by-Side Preview:** Saves both segmented images to disk and displays them in a stacked Matplotlib figure.

## Result

<div align="center">
<img src="Result/input.jpg" width="200">
<img src="Result/input_ncut_b.jpg" width="200">
<img src="Result/input_ncut_g.jpg" width="200">
<img src="Result/input_ncut_r.jpg" width="200">
<img src="Result/input_normalized_cut.jpg" width="200">
<img src="Result/input_slic.jpg" width="200">
<img src="Result/input_slic_b.jpg" width="200">
<img src="Result/input_slic_g.jpg" width="200">
<img src="Result/input_slic_r.jpg" width="200">
</div>

## Prerequisites
- **Python 3.8+**
- **Required Packages:**
  ```bash
  pip install scikit-image pillow matplotlib
