package ocr

import (
	"fmt"
	"image"

	"github.com/doanngocthanh9x/deepapp_go_ocr_project/projects/go-paddle-ocr/pkg/utils"
)

// PaddleOCR is the main OCR pipeline
type PaddleOCR struct {
	detector   *Detector
	classifier *Classifier
	recognizer *Recognizer
	config     *Config
}

// NewPaddleOCR creates a new OCR pipeline
func NewPaddleOCR(config *Config) (*PaddleOCR, error) {
	// Initialize detector
	detector, err := NewDetector(config.DetModelPath, config.UseGPU, config.NumThreads)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize detector: %w", err)
	}

	// Initialize classifier (optional)
	classifier, err := NewClassifier(config.ClsModelPath, config.UseGPU, config.NumThreads)
	if err != nil {
		detector.Close()
		return nil, fmt.Errorf("failed to initialize classifier: %w", err)
	}

	// Initialize recognizer
	recognizer, err := NewRecognizer(config.RecModelPath, config.DictPath, config.UseGPU, config.NumThreads)
	if err != nil {
		detector.Close()
		if classifier != nil {
			classifier.Close()
		}
		return nil, fmt.Errorf("failed to initialize recognizer: %w", err)
	}

	return &PaddleOCR{
		detector:   detector,
		classifier: classifier,
		recognizer: recognizer,
		config:     config,
	}, nil
}

// OCR performs the complete OCR pipeline
func (p *PaddleOCR) OCR(img image.Image) (*OCRResult, error) {
	// Step 1: Detect text regions
	boxes, err := p.detector.Detect(img)
	if err != nil {
		return nil, fmt.Errorf("detection failed: %w", err)
	}

	result := &OCRResult{
		Boxes:      make([]TextBox, 0, len(boxes)),
		Image:      img,
		TotalBoxes: len(boxes),
	}

	// Step 2 & 3: Classify and recognize each text region
	for i, box := range boxes {
		// Crop text region
		croppedImg, err := utils.CropImage(img, box.Box)
		if err != nil {
			fmt.Printf("Warning: failed to crop box %d: %v\n", i, err)
			continue
		}

		// Classify angle (if classifier is available)
		if p.classifier != nil {
			angle, err := p.classifier.Classify(croppedImg)
			if err != nil {
				fmt.Printf("Warning: classification failed for box %d: %v\n", i, err)
			} else if angle == 180.0 {
				// Rotate image if needed
				croppedImg = utils.RotateImage180(croppedImg)
				box.Angle = angle
			}
		}

		// Recognize text
		text, score, err := p.recognizer.Recognize(croppedImg)
		if err != nil {
			fmt.Printf("Warning: recognition failed for box %d: %v\n", i, err)
			continue
		}

		box.Text = text
		box.Score = score
		result.Boxes = append(result.Boxes, box)
	}

	return result, nil
}

// Close releases all resources
func (p *PaddleOCR) Close() error {
	var errs []error

	if err := p.detector.Close(); err != nil {
		errs = append(errs, err)
	}

	if p.classifier != nil {
		if err := p.classifier.Close(); err != nil {
			errs = append(errs, err)
		}
	}

	if err := p.recognizer.Close(); err != nil {
		errs = append(errs, err)
	}

	if len(errs) > 0 {
		return fmt.Errorf("errors during cleanup: %v", errs)
	}

	return nil
}
