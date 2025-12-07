package preprocessing

import (
	"image"
	"image/color"
	"math"
)

// PreprocessDetection prepares image for text detection
func PreprocessDetection(img image.Image, targetHeight, targetWidth int) ([]float32, image.Point, error) {
	// Get original size
	bounds := img.Bounds()
	originalSize := image.Point{X: bounds.Dx(), Y: bounds.Dy()}

	// Resize while maintaining aspect ratio
	resized := ResizeWithAspectRatio(img, targetHeight, targetWidth)

	// Normalize and convert to CHW format
	tensor := ImageToTensor(resized, true)

	return tensor, originalSize, nil
}

// PreprocessClassification prepares image for angle classification
func PreprocessClassification(img image.Image, targetHeight, targetWidth int) ([]float32, error) {
	// Resize to fixed size
	resized := ResizeImage(img, targetHeight, targetWidth)

	// Normalize and convert to CHW format
	tensor := ImageToTensor(resized, true)

	return tensor, nil
}

// PreprocessRecognition prepares image for text recognition
func PreprocessRecognition(img image.Image, targetHeight, targetWidth int) ([]float32, int, error) {
	bounds := img.Bounds()
	width := bounds.Dx()
	height := bounds.Dy()

	// Calculate aspect ratio
	aspectRatio := float64(width) / float64(height)

	// Calculate new width maintaining aspect ratio
	newWidth := int(float64(targetHeight) * aspectRatio)
	if newWidth > targetWidth {
		newWidth = targetWidth
	}

	// Resize image
	resized := ResizeImage(img, targetHeight, newWidth)

	// Normalize and convert to CHW format
	tensor := ImageToTensor(resized, true)

	return tensor, newWidth, nil
}

// ResizeImage resizes image to target dimensions
func ResizeImage(img image.Image, height, width int) image.Image {
	bounds := img.Bounds()
	src := image.NewRGBA(bounds)

	// Copy original image
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			src.Set(x, y, img.At(x, y))
		}
	}

	// Create new image with target size
	dst := image.NewRGBA(image.Rect(0, 0, width, height))

	// Bilinear interpolation resize
	xRatio := float64(bounds.Dx()) / float64(width)
	yRatio := float64(bounds.Dy()) / float64(height)

	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			srcX := float64(x) * xRatio
			srcY := float64(y) * yRatio

			// Get the four surrounding pixels
			x1 := int(srcX)
			y1 := int(srcY)
			x2 := min(x1+1, bounds.Dx()-1)
			y2 := min(y1+1, bounds.Dy()-1)

			// Get colors
			c1 := src.At(bounds.Min.X+x1, bounds.Min.Y+y1)
			c2 := src.At(bounds.Min.X+x2, bounds.Min.Y+y1)
			c3 := src.At(bounds.Min.X+x1, bounds.Min.Y+y2)
			c4 := src.At(bounds.Min.X+x2, bounds.Min.Y+y2)

			// Bilinear interpolation
			xWeight := srcX - float64(x1)
			yWeight := srcY - float64(y1)

			r1, g1, b1, a1 := c1.RGBA()
			r2, g2, b2, a2 := c2.RGBA()
			r3, g3, b3, a3 := c3.RGBA()
			r4, g4, b4, a4 := c4.RGBA()

			r := interpolate(r1, r2, r3, r4, xWeight, yWeight)
			g := interpolate(g1, g2, g3, g4, xWeight, yWeight)
			b := interpolate(b1, b2, b3, b4, xWeight, yWeight)
			a := interpolate(a1, a2, a3, a4, xWeight, yWeight)

			dst.Set(x, y, color.RGBA{
				R: uint8(r >> 8),
				G: uint8(g >> 8),
				B: uint8(b >> 8),
				A: uint8(a >> 8),
			})
		}
	}

	return dst
}

// ResizeWithAspectRatio resizes image maintaining aspect ratio and pads to target size
func ResizeWithAspectRatio(img image.Image, targetHeight, targetWidth int) image.Image {
	bounds := img.Bounds()
	width := bounds.Dx()
	height := bounds.Dy()

	// Calculate scale factor
	scaleH := float64(targetHeight) / float64(height)
	scaleW := float64(targetWidth) / float64(width)
	scale := math.Min(scaleH, scaleW)

	// Calculate new dimensions
	newWidth := int(float64(width) * scale)
	newHeight := int(float64(height) * scale)

	// Resize image
	resized := ResizeImage(img, newHeight, newWidth)

	// Create padded image (black background)
	padded := image.NewRGBA(image.Rect(0, 0, targetWidth, targetHeight))

	// Calculate padding offsets
	offsetX := (targetWidth - newWidth) / 2
	offsetY := (targetHeight - newHeight) / 2

	// Copy resized image to center of padded image
	for y := 0; y < newHeight; y++ {
		for x := 0; x < newWidth; x++ {
			padded.Set(x+offsetX, y+offsetY, resized.At(x, y))
		}
	}

	return padded
}

// ImageToTensor converts image to normalized tensor in CHW format
func ImageToTensor(img image.Image, normalize bool) []float32 {
	bounds := img.Bounds()
	width := bounds.Dx()
	height := bounds.Dy()

	// CHW format: channels * height * width
	tensor := make([]float32, 3*height*width)

	mean := []float32{0.485, 0.456, 0.406}
	std := []float32{0.229, 0.224, 0.225}

	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			r, g, b, _ := img.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()

			// Convert to float32 [0, 1]
			rf := float32(r>>8) / 255.0
			gf := float32(g>>8) / 255.0
			bf := float32(b>>8) / 255.0

			if normalize {
				// Normalize using ImageNet stats
				rf = (rf - mean[0]) / std[0]
				gf = (gf - mean[1]) / std[1]
				bf = (bf - mean[2]) / std[2]
			}

			// CHW format
			idx := y*width + x
			tensor[idx] = rf                // R channel
			tensor[height*width+idx] = gf   // G channel
			tensor[2*height*width+idx] = bf // B channel
		}
	}

	return tensor
}

// Helper functions
func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func interpolate(c1, c2, c3, c4 uint32, xWeight, yWeight float64) uint32 {
	top := float64(c1)*(1-xWeight) + float64(c2)*xWeight
	bottom := float64(c3)*(1-xWeight) + float64(c4)*xWeight
	return uint32(top*(1-yWeight) + bottom*yWeight)
}
