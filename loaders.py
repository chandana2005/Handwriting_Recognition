# =============================================================================
# FILE: loaders.py
# PURPOSE: Opens a PNG, JPEG, HEIC/HEIF image or a PDF and turns each page into an
#   upright RGB picture of a manageable size. The input file is never changed.
# WHERE IT FITS: First pipeline step; handwriting_ocr.py calls load_page() and
#   iter_pages() before layout analysis (layout.py).
# MAIN PARTS: PDF_DPI, MAX_SIDE, LoadedPage, _prepare, iter_pages, load_page
# =============================================================================
"""Image, HEIC and PDF loading without system-level dependencies.

Coordinates refer to the EXIF-transposed source, before automatic text rotation.
PDF pages use a rendered pixel frame. Inputs are never modified.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import numpy as np
from PIL import Image, ImageOps
from project_environment import configure_environment
configure_environment()

PDF_DPI = 220
MAX_SIDE = 1600


# -----------------------------------------------------------------------------
# LoadedPage
# Summary: Holds one loaded page: the file it came from, its one-based page
#   number, the RGB pixels and the page size before any shrinking.
# How it works:
#   1. A dataclass with the fields source, page, rgb and source_size.
#   2. source_size is the EXIF-corrected size before resizing, so boxes can be
#      mapped back to the original picture.
#   3. The size property gives the current (width, height) of rgb.
# Returns: a LoadedPage object when created.
# -----------------------------------------------------------------------------
@dataclass
class LoadedPage:
    source: str
    page: int
    rgb: np.ndarray
    source_size: tuple[int, int]

    # -----------------------------------------------------------------------------
    # size(self)
    # Summary: Width and height of the stored RGB picture.
    # Returns: (width, height) in pixels.
    # -----------------------------------------------------------------------------
    @property
    def size(self):
        return self.rgb.shape[1], self.rgb.shape[0]


# -----------------------------------------------------------------------------
# _prepare(image, source, page, max_side)
# Summary: Turns one opened Pillow image into a clean, upright RGB page that the
#   layout step can use.
# How it works:
#   1. Rotates/flips the image according to its EXIF orientation tag, so it is
#      upright as the camera intended.
#   2. Records that upright size as source_size.
#   3. Lays the picture on a white background, so transparent areas become
#      white, then converts it to RGB.
#   4. If max_side is given (it must be at least 32), shrinks the image so its
#      longest side is at most max_side, keeping the shape. Smaller images are
#      not enlarged.
#   5. Copies the pixels into a NumPy array.
# Returns: a LoadedPage.
# -----------------------------------------------------------------------------
def _prepare(image, source, page, max_side):
    image = ImageOps.exif_transpose(image)
    source_size = image.size
    rgba = image.convert('RGBA')
    white = Image.new('RGBA', rgba.size, 'white')
    white.alpha_composite(rgba)
    image = white.convert('RGB')
    if max_side is not None:
        if max_side < 32: raise ValueError('max_side must be at least 32')
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return LoadedPage(str(source), page, np.asarray(image).copy(), source_size)


# -----------------------------------------------------------------------------
# iter_pages(path, *, dpi=PDF_DPI, max_side=MAX_SIDE)
# Summary: Gives back every page of a file one at a time, so no PDF page is
#   silently dropped.
# How it works:
#   1. Checks that the file exists and that dpi is positive.
#   2. For a .pdf: opens it with PyMuPDF, refuses password-protected files,
#      renders each page as RGB at dpi (220 by default) and passes it to
#      _prepare with a one-based page number.
#   3. For .heic/.heif: registers the pillow_heif opener so Pillow can read it.
#   4. For any image: opens it with Pillow and yields it as page 1.
#   5. Read errors are raised again as ValueError with a clear message.
# Returns: a generator of LoadedPage objects.
# -----------------------------------------------------------------------------
def iter_pages(path, *, dpi=PDF_DPI, max_side=MAX_SIDE) -> Iterator[LoadedPage]:
    path = Path(path)
    if not path.is_file(): raise FileNotFoundError(path)
    if dpi <= 0: raise ValueError('dpi must be positive')
    if path.suffix.casefold() == '.pdf':
        import pymupdf
        try:
            with pymupdf.open(path) as document:
                if document.needs_pass: raise ValueError('Password-protected PDF is not supported')
                for index, page in enumerate(document, 1):
                    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
                    yield _prepare(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),path,index,max_side)
        except (RuntimeError, pymupdf.FileDataError) as error:
            raise ValueError(f'Could not read PDF: {path}') from error
    else:
        if path.suffix.casefold() in ('.heic','.heif'):
            import pillow_heif
            pillow_heif.register_heif_opener()
        try:
            with Image.open(path) as image:
                yield _prepare(image,path,1,max_side)
        except (OSError, SyntaxError) as error:
            raise ValueError(f'Could not read image: {path}') from error


# -----------------------------------------------------------------------------
# load_page(path, page=1, **kwargs)
# Summary: Loads a single page (counting from 1) from an image or PDF.
# How it works:
#   1. Checks that page is a positive whole number.
#   2. Walks through iter_pages until the page number matches.
#   3. Raises ValueError if the file has fewer pages.
# Returns: the LoadedPage for that page.
# -----------------------------------------------------------------------------
def load_page(path, page=1, **kwargs):
    if not isinstance(page,int) or page < 1: raise ValueError('page is a positive, one-based integer')
    for loaded in iter_pages(path, **kwargs):
        if loaded.page == page: return loaded
    raise ValueError(f'Page {page} does not exist in {path}')
