package ocr

import (
	"bufio"
	"fmt"
	"image"
	"os"

	"github.com/deepapp/go-paddle-ocr/internal/postprocessing"
	"github.com/deepapp/go-paddle-ocr/internal/preprocessing"
	ort "github.com/yalue/onnxruntime_go"
)

// Recognizer handles text recognition
type Recognizer struct {
	session     *ort.AdvancedSession
	inputShape  []int64
	inputName   string
	outputNames []string
	dictionary  []string
}

// NewRecognizer creates a new text recognizer
func NewRecognizer(modelPath, dictPath string, useGPU bool, numThreads int) (*Recognizer, error) {
	ortOptions, err := ort.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("failed to create session options: %w", err)
	}
	defer ortOptions.Destroy()

	if err := ortOptions.SetIntraOpNumThreads(numThreads); err != nil {
		return nil, fmt.Errorf("failed to set num threads: %w", err)
	}

	session, err := ort.NewAdvancedSession(modelPath, []string{"x"}, []string{"softmax_5.tmp_0"}, []interface{}{[]float32{}}, []interface{}{[]float32{}}, ortOptions)
	if err != nil {
		return nil, fmt.Errorf("failed to create ONNX session: %w", err)
	}

	// Load dictionary
	dictionary, err := loadDictionary(dictPath)
	if err != nil {
		session.Destroy()
		return nil, fmt.Errorf("failed to load dictionary: %w", err)
	}

	return &Recognizer{
		session:     session,
		inputShape:  []int64{1, 3, 48, 320},
		inputName:   "x",
		outputNames: []string{"softmax_5.tmp_0"},
		dictionary:  dictionary,
	}, nil
}

// Recognize extracts text from an image region
func (r *Recognizer) Recognize(img image.Image) (string, float32, error) {
	// Preprocess image
	inputTensor, actualWidth, err := preprocessing.PreprocessRecognition(img, int(r.inputShape[2]), int(r.inputShape[3]))
	if err != nil {
		return "", 0, fmt.Errorf("preprocessing failed: %w", err)
	}

	// Adjust input shape based on actual width
	dynamicShape := []int64{1, 3, r.inputShape[2], int64(actualWidth)}

	// Create ONNX tensor
	ortTensor, err := ort.NewTensor(dynamicShape, inputTensor)
	if err != nil {
		return "", 0, fmt.Errorf("failed to create tensor: %w", err)
	}
	defer ortTensor.Destroy()

	// Run inference
	outputs, err := r.session.Run([]ort.ArbitraryTensor{ortTensor})
	if err != nil {
		return "", 0, fmt.Errorf("inference failed: %w", err)
	}
	defer outputs[0].Destroy()

	// Get output data
	outputData := outputs[0].GetData().([]float32)
	outputShape := outputs[0].GetShape()

	// Postprocess to get text
	text, score := postprocessing.PostprocessRecognition(outputData, outputShape, r.dictionary)

	return text, score, nil
}

// Close releases resources
func (r *Recognizer) Close() error {
	if r.session != nil {
		return r.session.Destroy()
	}
	return nil
}

// loadDictionary loads character dictionary from file
func loadDictionary(path string) ([]string, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	var dict []string
	dict = append(dict, " ") // blank character for CTC

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		dict = append(dict, scanner.Text())
	}

	if err := scanner.Err(); err != nil {
		return nil, err
	}

	return dict, nil
}
