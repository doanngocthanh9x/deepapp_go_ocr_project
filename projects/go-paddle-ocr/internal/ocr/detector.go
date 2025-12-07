package ocr

import (
	"fmt"
	"image"

	"github.com/doanngocthanh9x/deepapp_go_ocr_project/projects/go-paddle-ocr/internal/postprocessing"
	"github.com/doanngocthanh9x/deepapp_go_ocr_project/projects/go-paddle-ocr/internal/preprocessing"
	ort "github.com/yalue/onnxruntime_go"
)

// Detector handles text detection
type Detector struct {
	session     *ort.AdvancedSession
	inputShape  []int64
	inputName   string
	outputNames []string
}

// NewDetector creates a new text detector
func NewDetector(modelPath string, useGPU bool, numThreads int) (*Detector, error) {
	// Set ONNX Runtime options
	ortOptions, err := ort.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("failed to create session options: %w", err)
	}
	defer ortOptions.Destroy()

	if err := ortOptions.SetIntraOpNumThreads(numThreads); err != nil {
		return nil, fmt.Errorf("failed to set num threads: %w", err)
	}

	if err := ortOptions.SetInterOpNumThreads(numThreads); err != nil {
		return nil, fmt.Errorf("failed to set inter-op threads: %w", err)
	}

	// Load model
	session, err := ort.NewAdvancedSession(modelPath, []string{"x"}, []string{"sigmoid_0.tmp_0"}, []interface{}{[]float32{}}, []interface{}{[]float32{}}, ortOptions)
	if err != nil {
		return nil, fmt.Errorf("failed to create ONNX session: %w", err)
	}

	return &Detector{
		session:     session,
		inputShape:  []int64{1, 3, 960, 960},
		inputName:   "x",
		outputNames: []string{"sigmoid_0.tmp_0"},
	}, nil
}

// Detect finds text regions in the image
func (d *Detector) Detect(img image.Image) ([]TextBox, error) {
	// Preprocess image
	inputTensor, originalSize, err := preprocessing.PreprocessDetection(img, int(d.inputShape[2]), int(d.inputShape[3]))
	if err != nil {
		return nil, fmt.Errorf("preprocessing failed: %w", err)
	}

	// Create ONNX tensor
	ortTensor, err := ort.NewTensor(d.inputShape, inputTensor)
	if err != nil {
		return nil, fmt.Errorf("failed to create tensor: %w", err)
	}
	defer ortTensor.Destroy()

	// Run inference
	outputs, err := d.session.Run([]ort.ArbitraryTensor{ortTensor})
	if err != nil {
		return nil, fmt.Errorf("inference failed: %w", err)
	}
	defer outputs[0].Destroy()

	// Get output data
	outputData := outputs[0].GetData().([]float32)
	outputShape := outputs[0].GetShape()

	// Postprocess to get text boxes
	boxes := postprocessing.PostprocessDetection(outputData, outputShape, originalSize, img.Bounds().Dx(), img.Bounds().Dy())

	return boxes, nil
}

// Close releases resources
func (d *Detector) Close() error {
	if d.session != nil {
		return d.session.Destroy()
	}
	return nil
}
