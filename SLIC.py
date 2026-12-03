from pathlib import Path
from matplotlib import pyplot as plt
from PIL import Image
from skimage import color, io, segmentation

try:
    from skimage import graph
except ImportError:
    from skimage.future import graph  # Fallback for older scikit-image versions


def segment_image_slic_and_ncut(
    image_path: str,
    slic_output_path: str = "slic_segmented.jpg",
    cut_output_path: str = "normalized_cut_segmented.jpg",
    n_segments: int = 5000,
    compactness: float = 50.0,
    show_plot: bool = True,
) -> None:
    """Run SLIC superpixel segmentation followed by RAG normalized cut segmentation."""
    source_file = Path(image_path)
    if not source_file.exists():
        raise FileNotFoundError(
            f"Input image '{source_file}' was not found. "
            "Update 'IMAGE_PATH' with the path or file name of your image (e.g., 'your_image.jpg')."
        )

    img = io.imread(str(source_file))
    # Ensure 3 RGB channels if image has an alpha channel (RGBA)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]

    # Step 1: SLIC superpixel segmentation
    labels1 = segmentation.slic(
        img,
        compactness=compactness,
        n_segments=n_segments,
        start_label=1,
    )
    out1_float = color.label2rgb(labels1, img, kind="avg", bg_label=0)
    out1_uint8 = (out1_float * 255).clip(0, 255).astype("uint8")

    slic_out = Path(slic_output_path)
    slic_out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out1_uint8, mode="RGB").save(slic_out)

    # Step 2: Region Adjacency Graph (RAG) & Normalized Cut
    rag = graph.rag_mean_color(img, labels1, mode="similarity")
    labels2 = graph.cut_normalized(labels1, rag)
    out2_float = color.label2rgb(labels2, img, kind="avg", bg_label=0)
    out2_uint8 = (out2_float * 255).clip(0, 255).astype("uint8")

    cut_out = Path(cut_output_path)
    cut_out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out2_uint8, mode="RGB").save(cut_out)

    print(f"Saved SLIC result to '{slic_out}' and Normalized Cut result to '{cut_out}'.")

    if show_plot:
        fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True, figsize=(6, 8))
        ax[0].imshow(out1_float)
        ax[0].set_title("SLIC Superpixels")
        ax[1].imshow(out2_float)
        ax[1].set_title("Normalized Cut")

        for axis in ax:
            axis.axis("off")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Replace "your_image.jpg" with the actual file name or path of your target image.
    IMAGE_PATH = "your_image.jpg"
    SLIC_OUTPUT_PATH = "slic_segmented.jpg"
    CUT_OUTPUT_PATH = "normalized_cut_segmented.jpg"

    segment_image_slic_and_ncut(
        image_path=IMAGE_PATH,
        slic_output_path=SLIC_OUTPUT_PATH,
        cut_output_path=CUT_OUTPUT_PATH,
        n_segments=5000,
        compactness=50.0,
        show_plot=True,
    )
