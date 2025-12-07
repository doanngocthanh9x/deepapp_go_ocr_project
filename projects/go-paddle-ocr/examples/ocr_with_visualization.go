package main

import (
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	"image/png"
	_ "image/png"
	"os"
	"path/filepath"

	"github.com/doanngocthanh9x/deepapp_go_ocr_project/projects/go-paddle-ocr/internal/ocr"
	"github.com/doanngocthanh9x/deepapp_go_ocr_project/projects/go-paddle-ocr/pkg/utils"
)

func main() {
	// Configuration
	config := &ocr.Config{
		DetModelPath: "models/det_model.onnx",
		ClsModelPath: "models/cls_model.onnx",
		RecModelPath: "models/rec_model.onnx",
		DictPath:     "models/ppocr_keys_v1.txt",
		UseGPU:       false,
		NumThreads:   4,
	}

	// Initialize OCR
	fmt.Println("Initializing PaddleOCR...")
	paddleOCR, err := ocr.NewPaddleOCR(config)
	if err != nil {
		fmt.Printf("Failed to initialize OCR: %v\n", err)
		os.Exit(1)
	}
	defer paddleOCR.Close()

	// Load image
	if len(os.Args) < 2 {
		fmt.Println("Usage: go run main.go <image_path>")
		os.Exit(1)
	}

	imagePath := os.Args[1]
	fmt.Printf("Loading image: %s\n", imagePath)

	file, err := os.Open(imagePath)
	if err != nil {
		fmt.Printf("Failed to open image: %v\n", err)
		os.Exit(1)
	}
	defer file.Close()

	img, _, err := image.Decode(file)
	if err != nil {
		fmt.Printf("Failed to decode image: %v\n", err)
		os.Exit(1)
	}

	// Perform OCR
	fmt.Println("Performing OCR...")
	result, err := paddleOCR.OCR(img)
	if err != nil {
		fmt.Printf("OCR failed: %v\n", err)
		os.Exit(1)
	}

	// Draw boxes on image
	resultImg := img
	for _, box := range result.Boxes {
		resultImg = utils.DrawBoxes(resultImg, box.Box, color.RGBA{R: 0, G: 255, B: 0, A: 255}, 2)
	}

	// Save result image
	outputPath := "output_" + filepath.Base(imagePath)
	outputFile, err := os.Create(outputPath)
	if err != nil {
		fmt.Printf("Failed to create output file: %v\n", err)
		os.Exit(1)
	}
	defer outputFile.Close()

	if err := png.Encode(outputFile, resultImg); err != nil {
		fmt.Printf("Failed to save image: %v\n", err)
		os.Exit(1)
	}

	// Print results
	fmt.Printf("\nFound %d text regions:\n", result.TotalBoxes)
	for i, box := range result.Boxes {
		fmt.Printf("[%d] %s (%.2f%%)\n", i+1, box.Text, box.Score*100)
	}

	fmt.Printf("\nResult image saved to: %s\n", outputPath)
}
