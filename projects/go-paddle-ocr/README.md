# Go PaddleOCR

A high-performance OCR (Optical Character Recognition) library for Go, powered by PaddleOCR models and ONNX Runtime.

## Features

- ✅ Text Detection using PaddleOCR detection model
- ✅ Text Recognition using PaddleOCR recognition model  
- ✅ Text Angle Classification (optional)
- ✅ Pure Go implementation with ONNX Runtime
- ✅ CPU support (GPU support planned)
- ✅ Easy-to-use API

## Project Structure

```
go-paddle-ocr/
├── internal/
│   ├── ocr/           # Core OCR modules
│   ├── preprocessing/ # Image preprocessing
│   └── postprocessing/ # Output postprocessing
├── pkg/
│   └── utils/         # Utility functions
├── examples/          # Example applications
├── models/            # ONNX models and dictionary
└── test_images/       # Test images
```

## Installation

### Prerequisites

1. Go 1.18 or higher
2. ONNX Runtime library

### Install Dependencies

```bash
go mod download
```

## Usage

### Basic Example

```go
package main

import (
    "fmt"
    "image"
    _ "image/jpeg"
    "os"
    
    "github.com/deepapp/go-paddle-ocr/internal/ocr"
)

func main() {
    // Configure OCR
    config := &ocr.Config{
        DetModelPath: "models/det_model.onnx",
        ClsModelPath: "models/cls_model.onnx",
        RecModelPath: "models/rec_model.onnx",
        DictPath:     "models/ppocr_keys_v1.txt",
        UseGPU:       false,
        NumThreads:   4,
    }
    
    // Initialize OCR
    paddleOCR, err := ocr.NewPaddleOCR(config)
    if err != nil {
        panic(err)
    }
    defer paddleOCR.Close()
    
    // Load image
    file, _ := os.Open("test.jpg")
    img, _, _ := image.Decode(file)
    file.Close()
    
    // Perform OCR
    result, err := paddleOCR.OCR(img)
    if err != nil {
        panic(err)
    }
    
    // Print results
    for i, box := range result.Boxes {
        fmt.Printf("[%d] %s (%.2f%%)\n", i+1, box.Text, box.Score*100)
    }
}
```

### Run Examples

```bash
# Basic OCR
cd examples
go run basic_ocr.go ../test_images/sample.jpg

# OCR with visualization
go run ocr_with_visualization.go ../test_images/sample.jpg
```

## Models

Place the following ONNX models in the `models/` directory:

- `det_model.onnx` - Text detection model
- `cls_model.onnx` - Text angle classification model (optional)
- `rec_model.onnx` - Text recognition model
- `ppocr_keys_v1.txt` - Character dictionary

## Configuration Options

| Option | Type | Description |
|--------|------|-------------|
| DetModelPath | string | Path to detection model |
| ClsModelPath | string | Path to classification model (optional) |
| RecModelPath | string | Path to recognition model |
| DictPath | string | Path to character dictionary |
| UseGPU | bool | Enable GPU acceleration |
| NumThreads | int | Number of CPU threads |

## Performance Tips

1. Adjust `NumThreads` based on your CPU cores
2. Use smaller input images for faster processing
3. Disable classification if text orientation is consistent
4. Consider batch processing for multiple images

## Development Status

- [x] Phase 1: Core Detection Module
- [x] Phase 2: Recognition Module
- [x] Phase 3: Integration & Testing
- [ ] Phase 4: Optimization & GPU Support

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License

## Acknowledgments

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) - Original OCR models
- [ONNX Runtime Go](https://github.com/yalue/onnxruntime_go) - Go bindings for ONNX Runtime
