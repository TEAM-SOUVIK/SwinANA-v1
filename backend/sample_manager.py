class SampleManager:

    MAX_SAMPLES = 50

    def __init__(self):
        self.samples = {}
        self.next_id = 1

    def add_sample(self):

        if len(self.samples) >= self.MAX_SAMPLES:
            return None

        sample_id = self.next_id

        self.samples[sample_id] = {
            "name": f"Sample {sample_id:03d}",
            "images": []
        }

        self.next_id += 1

        return sample_id

    def delete_sample(self, sample_id):

        if sample_id in self.samples:
            del self.samples[sample_id]

    def add_images(self, sample_id, image_paths):

        if sample_id not in self.samples:
            return

        self.samples[sample_id]["images"].extend(image_paths)

    def clear(self):

        self.samples.clear()
        self.next_id = 1