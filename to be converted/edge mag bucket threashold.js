int numImages = 1000;  // Number of images to load
String imagePrefix = "shadow_1";  // Prefix for image filenames
String imageExtension = ".jpg";  // File extension for images
int canvasWidth = 2592;   // Canvas width
int canvasHeight = 1944;   // Canvas height
float threshold = 50.0;  // Threshold for edge detection
float edgeScalingFactor = 7.0; // Scaling factor for edge pixels

// Variables to control addition and subtraction effects
float additionFactor = 0.1;  // Factor to scale addition effect
float subtractionFactor = 0.7; // Factor to scale subtraction effect

int[][] pixelData;  // Array to hold accumulated pixel values
float maxAccumulatedValue = 0;  // Track the maximum accumulated value for normalization
float minAccumulatedValue = Float.MAX_VALUE; // Track the minimum accumulated value for normalization

void setup() {
  size(1920, 1080);  // Set canvas size

  // Initialize pixelData array
  pixelData = new int[canvasWidth][canvasHeight];
  for (int x = 0; x < canvasWidth; x++) {
    for (int y = 0; y < canvasHeight; y++) {
      pixelData[x][y] = 128;  // Initialize with neutral grey (128)
    }
  }

  println("Processing images...");

  // Process images one by one
  for (int i = 0; i < numImages; i++) {
    String filename = imagePrefix + nf(i, 4) + imageExtension;  // Construct filename
    PImage img = loadImage(filename);
    if (img == null) {
      println("Failed to load image: " + filename);
      continue;
    }

    // Apply edge detection
    PImage edgeImage = applyEdgeDetection(img);

    // Process the image and update the pixelData
    processImageData(img, edgeImage);

    img = null;  // Clear the loaded image from memory
    edgeImage = null;  // Clear the edge-detected image from memory
    System.gc();  // Suggest to the JVM to perform garbage collection
  }

  // Normalize the accumulated pixel values and create the final image
  PImage finalImage = createImage(canvasWidth, canvasHeight, RGB);
  normalizeAndCreateImage(finalImage);

  // Display the final image
  image(finalImage, 0, 0);

  // Save the final image
  String finalFilename = "final_composite.jpg";
  println("Saving final image: " + finalFilename);
  finalImage.save(finalFilename);
  println("Final image saved as '" + finalFilename + "'");
}

PImage applyEdgeDetection(PImage src) {
  PImage edgeImg = createImage(src.width, src.height, RGB);
  edgeImg.loadPixels();
  
  src.loadPixels();

  for (int y = 1; y < src.height - 1; y++) {
    for (int x = 1; x < src.width - 1; x++) {
      // Apply Sobel edge detection
      float gx = (-1 * brightness(src.pixels[(x - 1) + (y - 1) * src.width]) +
                  1 * brightness(src.pixels[(x + 1) + (y - 1) * src.width]) +
                  -2 * brightness(src.pixels[(x - 1) + y * src.width]) +
                  2 * brightness(src.pixels[(x + 1) + y * src.width]) +
                  -1 * brightness(src.pixels[(x - 1) + (y + 1) * src.width]) +
                  1 * brightness(src.pixels[(x + 1) + (y + 1) * src.width]));

      float gy = (-1 * brightness(src.pixels[(x - 1) + (y - 1) * src.width]) +
                  -2 * brightness(src.pixels[x + (y - 1) * src.width]) +
                  -1 * brightness(src.pixels[(x + 1) + (y - 1) * src.width]) +
                  1 * brightness(src.pixels[(x - 1) + (y + 1) * src.width]) +
                  2 * brightness(src.pixels[x + (y + 1) * src.width]) +
                  1 * brightness(src.pixels[(x + 1) + (y + 1) * src.width]));

      float magnitude = sqrt(gx * gx + gy * gy);
      edgeImg.pixels[x + y * edgeImg.width] = color(magnitude);
    }
  }
  
  edgeImg.updatePixels();
  return edgeImg;
}

void processImageData(PImage src, PImage edgeImage) {
  src.loadPixels();
  edgeImage.loadPixels();

  for (int sy = 0; sy < src.height; sy++) {
    for (int sx = 0; sx < src.width; sx++) {
      if (sx < canvasWidth && sy < canvasHeight) {
        int srcIndex = sx + sy * src.width;
        int srcPixel = src.pixels[srcIndex];
        int edgePixel = edgeImage.pixels[srcIndex];
        float srcBrightness = brightness(srcPixel);
        float edgeBrightness = brightness(edgePixel);

        // Determine if the pixel is an edge pixel
        float effect = (srcBrightness > threshold) ? additionFactor : -subtractionFactor;
        pixelData[sx][sy] += (int)(srcBrightness * effect * (edgeBrightness > 0 ? edgeScalingFactor : 1.0));

        // Track the maximum and minimum values
        if (pixelData[sx][sy] > maxAccumulatedValue) {
          maxAccumulatedValue = pixelData[sx][sy];
        }
        if (pixelData[sx][sy] < minAccumulatedValue) {
          minAccumulatedValue = pixelData[sx][sy];
        }
      }
    }
  }
}

void normalizeAndCreateImage(PImage img) {
  img.loadPixels();
  
  for (int x = 0; x < canvasWidth; x++) {
    for (int y = 0; y < canvasHeight; y++) {
      float accumulatedValue = pixelData[x][y];
      
      // Normalize and map gradient
      float normalizedValue = map(accumulatedValue, minAccumulatedValue, maxAccumulatedValue, 0, 255);
      
      img.pixels[x + y * canvasWidth] = color(normalizedValue);
    }
  }
  
  img.updatePixels();
}