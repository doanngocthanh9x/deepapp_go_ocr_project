package postprocessing

import (
	"image"

	"github.com/doanngocthanh9x/deepapp_go_ocr_project/projects/go-paddle-ocr/internal/ocr"
)

// PostprocessDetection converts detection output to text boxes
func PostprocessDetection(outputData []float32, outputShape []int64, originalSize image.Point, originalWidth, originalHeight int) []ocr.TextBox {
	// outputShape: [1, 1, H, W]
	height := int(outputShape[2])
	width := int(outputShape[3])

	// Threshold for binary mask
	threshold := float32(0.3)

	// Create binary mask
	mask := make([][]bool, height)
	for i := range mask {
		mask[i] = make([]bool, width)
		for j := range mask[i] {
			mask[i][j] = outputData[i*width+j] > threshold
		}
	}

	// Find contours
	contours := findContours(mask)

	// Convert contours to text boxes
	boxes := make([]ocr.TextBox, 0, len(contours))
	scaleX := float32(originalWidth) / float32(width)
	scaleY := float32(originalHeight) / float32(height)

	for _, contour := range contours {
		if len(contour) < 4 {
			continue
		}

		// Get minimum area rectangle
		box := getMinAreaRect(contour)
		if box == nil || len(box) != 4 {
			continue
		}

		// Scale back to original image size
		scaledBox := make([]image.Point, 4)
		for i, pt := range box {
			scaledBox[i] = image.Point{
				X: int(float32(pt.X) * scaleX),
				Y: int(float32(pt.Y) * scaleY),
			}
		}

		// Calculate confidence score (mean value in the box region)
		score := calculateBoxScore(outputData, width, height, box)

		boxes = append(boxes, ocr.TextBox{
			Box:   scaledBox,
			Score: score,
		})
	}

	return boxes
}

// PostprocessRecognition converts recognition output to text
func PostprocessRecognition(outputData []float32, outputShape []int64, dictionary []string) (string, float32) {
	// outputShape: [1, T, vocab_size]
	timeSteps := int(outputShape[1])
	vocabSize := int(outputShape[2])

	// CTC decoding
	var text string
	var totalScore float32
	var count int
	lastChar := -1

	for t := 0; t < timeSteps; t++ {
		// Find max probability character
		maxIdx := 0
		maxProb := outputData[t*vocabSize]

		for i := 1; i < vocabSize; i++ {
			prob := outputData[t*vocabSize+i]
			if prob > maxProb {
				maxProb = prob
				maxIdx = i
			}
		}

		// CTC decoding: skip blank (0) and repeated characters
		if maxIdx != 0 && maxIdx != lastChar {
			if maxIdx < len(dictionary) {
				text += dictionary[maxIdx]
				totalScore += maxProb
				count++
			}
		}
		lastChar = maxIdx
	}

	avgScore := float32(0)
	if count > 0 {
		avgScore = totalScore / float32(count)
	}

	return text, avgScore
}

// findContours finds connected components in binary mask
func findContours(mask [][]bool) [][]image.Point {
	height := len(mask)
	if height == 0 {
		return nil
	}
	width := len(mask[0])

	visited := make([][]bool, height)
	for i := range visited {
		visited[i] = make([]bool, width)
	}

	var contours [][]image.Point

	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			if mask[y][x] && !visited[y][x] {
				contour := bfs(mask, visited, x, y, width, height)
				if len(contour) > 10 { // Minimum contour size
					contours = append(contours, contour)
				}
			}
		}
	}

	return contours
}

// bfs performs breadth-first search to find contour
func bfs(mask, visited [][]bool, startX, startY, width, height int) []image.Point {
	queue := []image.Point{{X: startX, Y: startY}}
	visited[startY][startX] = true
	contour := []image.Point{{X: startX, Y: startY}}

	dirs := []image.Point{{0, 1}, {1, 0}, {0, -1}, {-1, 0}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}}

	for len(queue) > 0 {
		pt := queue[0]
		queue = queue[1:]

		for _, dir := range dirs {
			nx := pt.X + dir.X
			ny := pt.Y + dir.Y

			if nx >= 0 && nx < width && ny >= 0 && ny < height && mask[ny][nx] && !visited[ny][nx] {
				visited[ny][nx] = true
				queue = append(queue, image.Point{X: nx, Y: ny})
				contour = append(contour, image.Point{X: nx, Y: ny})
			}
		}
	}

	return contour
}

// getMinAreaRect finds minimum area rectangle enclosing points
func getMinAreaRect(points []image.Point) []image.Point {
	if len(points) < 4 {
		return nil
	}

	// Find convex hull first (simplified: use extreme points)
	minX, minY := points[0].X, points[0].Y
	maxX, maxY := points[0].X, points[0].Y

	for _, pt := range points {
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

	// Return bounding box as rectangle
	return []image.Point{
		{X: minX, Y: minY},
		{X: maxX, Y: minY},
		{X: maxX, Y: maxY},
		{X: minX, Y: maxY},
	}
}

// calculateBoxScore calculates average score in box region
func calculateBoxScore(data []float32, width, height int, box []image.Point) float32 {
	if len(box) != 4 {
		return 0
	}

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

	var sum float32
	count := 0

	for y := minY; y <= maxY && y < height; y++ {
		for x := minX; x <= maxX && x < width; x++ {
			sum += data[y*width+x]
			count++
		}
	}

	if count == 0 {
		return 0
	}
	return sum / float32(count)
}
