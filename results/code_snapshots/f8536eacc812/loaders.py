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


@dataclass
class LoadedPage:
    source: str
    page: int
    rgb: np.ndarray
    source_size: tuple[int, int]

    @property
    def size(self):
        return self.rgb.shape[1], self.rgb.shape[0]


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


def load_page(path, page=1, **kwargs):
    if not isinstance(page,int) or page < 1: raise ValueError('page is a positive, one-based integer')
    for loaded in iter_pages(path, **kwargs):
        if loaded.page == page: return loaded
    raise ValueError(f'Page {page} does not exist in {path}')
