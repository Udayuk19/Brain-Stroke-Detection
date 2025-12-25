# Deployment Guide

## System Requirements

### Hardware Requirements

- **CPU**: Intel i5 or equivalent (Intel i7/AMD Ryzen 7 recommended)
- **RAM**: 8GB minimum (16GB recommended)
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended for faster inference)
- **Storage**: 500MB available space for application, additional space for temporary files

### Software Requirements

- **Operating System**: Windows 10/11, Linux (Ubuntu 18.04+), or macOS 10.15+
- **Python**: 3.8 or higher
- **Dependencies**: See [requirements.txt](requirements.txt)
- **CUDA**: 11.2 or higher (for GPU acceleration, optional)

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd brain-stroke-detection
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify Model Files

Ensure the following pre-trained models are in the [models](models) directory:
- [brain_stroke.h5](models/brain_stroke.h5) - 5-class VGG19 classifier
- [unet_segmentation.pth](models/unet_segmentation.pth) - U-Net segmentation model

## Configuration

### Environment Variables

The system supports the following environment variables:

```bash
# Web application settings
export FLASK_ENV=production
export FLASK_APP=src/webapp/app.py
export SECRET_KEY=your-secret-key

# Model paths (optional, defaults to models/ directory)
export VGG_MODEL_PATH=models/brain_stroke.h5
export UNET_MODEL_PATH=models/unet_segmentation.pth

# Temporary directory (optional, defaults to tmp/)
export TMP_DIR=/path/to/temp/directory

# PACS/EMR integration settings
export PACS_HOST=pacs.example.com
export PACS_PORT=104
export EMR_API_URL=https://emr.example.com/api
```

### Model Configuration

The system is designed to work with the two provided pre-trained models:
1. **brain_stroke.h5** - A 5-class VGG19-based classifier for stroke detection
2. **unet_segmentation.pth** - A U-Net model for stroke lesion segmentation

These models support both CT and MRI scans and provide state-of-the-art performance for stroke detection and localization.

## Running the Application

### Web Application

To start the web application in production mode:

```bash
cd src/webapp
gunicorn --bind 0.0.0.0:5000 app:app
```

Or for development/testing:

```bash
cd src/webapp
python app.py
```

The application will be available at `http://localhost:5000`

### Command Line Interface

Process individual scans:

```bash
python src/cli/process_scan.py --input path/to/scan.dcm --output path/to/report.pdf
```

Batch processing:

```bash
python src/cli/batch_process.py --input-dir path/to/scans/ --output-dir path/to/reports/
```

## Integration with Hospital Systems

### PACS Integration

Configure PACS connection settings in environment variables or configuration files:

```bash
export PACS_HOST=pacs.example.com
export PACS_PORT=104
export PACS_AE_TITLE=PACS_SERVER
export CLIENT_AE_TITLE=STROKE_DETECTOR
```

### EMR Integration

Configure EMR API connection:

```bash
export EMR_API_URL=https://emr.example.com/api
export EMR_API_KEY=your-api-key
```

## Monitoring and Maintenance

### Model Performance Monitoring

The system includes built-in monitoring capabilities:

```bash
# Run continuous monitoring
python src/monitoring/model_monitor.py --continuous --check-interval 3600

# Run single monitoring check
python src/monitoring/model_monitor.py
```

### Model Validation

Regularly validate model performance:

```bash
python src/validation/validate_models.py --dataset path/to/validation/data --output latest_validation.json
```

### Log Management

Logs are written to:
- Web application: `src/webapp/app.log`
- PACS/EMR integration: `src/integration/pacs_emr_integration.log`
- Model monitoring: `src/monitoring/model_monitor.log`

## Security Considerations

### Data Privacy

- All processing is performed locally (no data leaves the system)
- Patient data is not stored permanently
- Temporary files are automatically cleaned up
- DICOM files are processed in memory when possible

### Network Security

- Use HTTPS for all external communications
- Validate all inputs and file uploads
- Implement proper authentication for API endpoints
- Regularly update dependencies to address security vulnerabilities

### Access Control

- Restrict access to the web interface
- Use strong authentication for administrative functions
- Implement role-based access control where appropriate
- Regularly review and audit access logs

## Troubleshooting

### Common Issues

1. **Model loading failures**
   - Verify model files exist in the [models](models) directory
   - Check file permissions
   - Ensure sufficient memory is available

2. **CUDA errors**
   - Verify CUDA installation
   - Check GPU driver compatibility
   - Consider running on CPU if GPU issues persist

3. **PACS connection failures**
   - Verify network connectivity to PACS server
   - Check AE titles and port configuration
   - Confirm firewall settings

### Performance Optimization

1. **GPU Acceleration**
   - Install CUDA and cuDNN libraries
   - Use GPU-enabled TensorFlow/PyTorch builds
   - Monitor GPU memory usage

2. **Memory Management**
   - Adjust batch sizes for processing
   - Enable garbage collection in long-running processes
   - Monitor system memory usage

## Backup and Recovery

### Data Backup

- Regularly backup model files
- Archive validation reports
- Maintain configuration backups

### Disaster Recovery

- Document system configuration
- Maintain installation scripts
- Test recovery procedures regularly

## Updates and Upgrades

### Updating Models

To update the pre-trained models:
1. Backup current model files
2. Replace with new model files
3. Verify model compatibility
4. Run validation tests

### System Updates

To update the application:
1. Backup configuration files
2. Pull latest code from repository
3. Update dependencies: `pip install -r requirements.txt`
4. Restart services
5. Run validation tests

## Support

For support, please contact the development team or refer to the documentation.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.