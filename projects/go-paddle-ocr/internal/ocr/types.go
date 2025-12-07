package ocr

import (
	"image"
)

// TextBox represents a detected text region
type TextBox struct {
	Box   []image.Point // 4 corner points of the text box
	Score float32       // confidence score
	Text  string        // recognized text
	Angle float32       // rotation angle (for classification)
}

// OCRResult contains the complete OCR output
type OCRResult struct {
	Boxes      []TextBox
	Image      image.Image
	TotalBoxes int
}

// Config holds OCR configuration
type Config struct {
	DetModelPath string
	ClsModelPath string
	RecModelPath string
	DictPath     string
	UseGPU       bool
	NumThreads   int
}
