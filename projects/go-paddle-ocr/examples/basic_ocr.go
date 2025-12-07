package main

import (
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"

	"github.com/doanngocthanh9x/deepapp_go_ocr_project/projects/go-paddle-ocr/internal/ocr"
)

func main() {
	// Configuration
	config := &ocr.Config{
		DetModelPath: "models/det_model.onnx",
		ClsModelPath: "models/cls_model.onnx", // Optional, set to "" to disable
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

	// Print results
	fmt.Printf("\nFound %d text regions:\n", result.TotalBoxes)
	fmt.Println("=" + string(make([]byte, 60)) + "=")

	for i, box := range result.Boxes {
		fmt.Printf("\n[Box %d]\n", i+1)
		fmt.Printf("Text: %s\n", box.Text)
		fmt.Printf("Confidence: %.2f%%\n", box.Score*100)
		fmt.Printf("Position: [(%d,%d), (%d,%d), (%d,%d), (%d,%d)]\n",
			box.Box[0].X, box.Box[0].Y,
			box.Box[1].X, box.Box[1].Y,
			box.Box[2].X, box.Box[2].Y,
			box.Box[3].X, box.Box[3].Y)
		if box.Angle != 0 {
			fmt.Printf("Angle: %.0f°\n", box.Angle)
		}
	}

	fmt.Println("\n" + string(make([]byte, 62)) + "=")
	fmt.Println("OCR completed successfully!")
}
