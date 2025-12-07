package utils

import (
	"fmt"
	"image"
	"image/color"
)

// CropImage crops a region from image based on box points
func CropImage(img image.Image, box []image.Point) (image.Image, error) {
	if len(box) != 4 {
		return nil, fmt.Errorf("box must have 4 points")
	}

	// Find bounding box
	minX, maxX := box[0].X, box[0].X
	minY, maxY := box[0].Y, box[0].Y

	for _, pt := range box {
		if pt.X < minX {
			minX = pt.X
		}
		if pt.X > maxX {
			maxX = pt.X
		}
		if pt.Y < minY {
			minY = pt.Y
		}
		if pt.Y > maxY {
			maxY = pt.Y
		}
	}

	// Ensure bounds are within image
	bounds := img.Bounds()
	minX = max(minX, bounds.Min.X)
	maxX = min(maxX, bounds.Max.X)
	minY = max(minY, bounds.Min.Y)
	maxY = min(maxY, bounds.Max.Y)

	if minX >= maxX || minY >= maxY {
		return nil, fmt.Errorf("invalid crop region")
	}

	// Create cropped image
	width := maxX - minX
	height := maxY - minY
	cropped := image.NewRGBA(image.Rect(0, 0, width, height))

	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			cropped.Set(x, y, img.At(minX+x, minY+y))
		}
	}

	return cropped, nil
}

// RotateImage180 rotates image by 180 degrees
func RotateImage180(img image.Image) image.Image {
	bounds := img.Bounds()
	width := bounds.Dx()
	height := bounds.Dy()

	rotated := image.NewRGBA(image.Rect(0, 0, width, height))

	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			rotated.Set(width-1-x, height-1-y, img.At(bounds.Min.X+x, bounds.Min.Y+y))
		}
	}

	return rotated
}

// DrawBoxes draws text boxes on image
func DrawBoxes(img image.Image, boxes []image.Point, col color.Color, thickness int) image.Image {
	bounds := img.Bounds()
	result := image.NewRGBA(bounds)

	// Copy original image
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			result.Set(x, y, img.At(x, y))
		}
	}

	// Draw lines between points
	if len(boxes) < 2 {
		return result
	}

	for i := 0; i < len(boxes); i++ {
		p1 := boxes[i]
		p2 := boxes[(i+1)%len(boxes)]
		drawLine(result, p1, p2, col, thickness)
	}

	return result
}

// drawLine draws a line between two points
func drawLine(img *image.RGBA, p1, p2 image.Point, col color.Color, thickness int) {
	dx := abs(p2.X - p1.X)
	dy := abs(p2.Y - p1.Y)

	var sx, sy int
	if p1.X < p2.X {
		sx = 1
	} else {
		sx = -1
	}
	if p1.Y < p2.Y {
		sy = 1
	} else {
		sy = -1
	}

	err := dx - dy

	x, y := p1.X, p1.Y

	for {
		// Draw thick line
		for dy := -thickness / 2; dy <= thickness/2; dy++ {
			for dx := -thickness / 2; dx <= thickness/2; dx++ {
				img.Set(x+dx, y+dy, col)
			}
		}

		if x == p2.X && y == p2.Y {
			break
		}

		e2 := 2 * err
		if e2 > -dy {
			err -= dy
			x += sx
		}
		if e2 < dx {
			err += dx
			y += sy
		}
	}
}

// Helper functions
func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
