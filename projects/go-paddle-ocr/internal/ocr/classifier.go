package ocr

import (
	"fmt"
	"image"

	"github.com/doanngocthanh9x/deepapp_go_ocr_project/projects/go-paddle-ocr/internal/preprocessing"
	ort "github.com/yalue/onnxruntime_go"
)

// Classifier handles text angle classification
type Classifier struct {
	session     *ort.AdvancedSession
	inputShape  []int64
	inputName   string
	outputNames []string
}

// NewClassifier creates a new text angle classifier
func NewClassifier(modelPath string, useGPU bool, numThreads int) (*Classifier, error) {
	if modelPath == "" {
		// Classification is optional
		return nil, nil
	}

	ortOptions, err := ort.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("failed to create session options: %w", err)
	}
	defer ortOptions.Destroy()

	if err := ortOptions.SetIntraOpNumThreads(numThreads); err != nil {
		return nil, fmt.Errorf("failed to set num threads: %w", err)
	}

	session, err := ort.NewAdvancedSession(modelPath, []string{"x"}, []string{"softmax_2.tmp_0"}, []interface{}{[]float32{}}, []interface{}{[]float32{}}, ortOptions)
	if err != nil {
		return nil, fmt.Errorf("failed to create ONNX session: %w", err)
	}

	return &Classifier{
		session:     session,
		inputShape:  []int64{1, 3, 48, 192},
		inputName:   "x",
		outputNames: []string{"softmax_2.tmp_0"},
	}, nil
}

// Classify determines the rotation angle of text
func (c *Classifier) Classify(img image.Image) (float32, error) {
	if c == nil {
		return 0, nil
	}

	// Preprocess image
	inputTensor, err := preprocessing.PreprocessClassification(img, int(c.inputShape[2]), int(c.inputShape[3]))
	if err != nil {
		return 0, fmt.Errorf("preprocessing failed: %w", err)
	}

	// Create ONNX tensor
	ortTensor, err := ort.NewTensor(c.inputShape, inputTensor)
	if err != nil {
		return 0, fmt.Errorf("failed to create tensor: %w", err)
	}
	defer ortTensor.Destroy()

	// Run inference
	outputs, err := c.session.Run([]ort.ArbitraryTensor{ortTensor})
	if err != nil {
		return 0, fmt.Errorf("inference failed: %w", err)
	}
	defer outputs[0].Destroy()

	// Get output probabilities
	outputData := outputs[0].GetData().([]float32)

	// Determine angle (0 or 180 degrees)
	if outputData[1] > outputData[0] {
		return 180.0, nil
	}
	return 0.0, nil
}

// Close releases resources
func (c *Classifier) Close() error {
	if c != nil && c.session != nil {
		return c.session.Destroy()
	}
	return nil
}
