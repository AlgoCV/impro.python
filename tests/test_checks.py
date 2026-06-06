import unittest

from impro import (
    AliasingNotSupported,
    BinaryOperation,
    Ca256,
    Fft,
    Freq256,
    GrayOperation,
    Hist256,
    HistogramOperation,
    ImageDimensions,
    Img16,
    Img256,
    ImgBw,
    IncompatibleDimensions,
    IndexOutOfBounds,
    InvalidDimensions,
    InvalidElementCount,
    InvalidKernel,
    InvalidShape,
    Kernel256,
    NonlinearOp,
    SegConn,
    ShapeBw,
)


class ImProChecks(unittest.TestCase):
    def expect_error(self, expected, body):
        with self.assertRaises(type(expected)) as context:
            body()
        self.assertEqual(context.exception, expected)

    def test_grayscale_allocation_copies_and_applies_operations(self):
        zeroed = Img256(2, 1)
        self.assertEqual(zeroed.read_pixels(), [0, 0])

        lhs = Img256.from_pixels(4, 1, [250, 10, 0xCC, 0xAA])
        rhs = Img256.from_pixels(4, 1, [10, 20, 0xAA, 0x0F])

        lhs.apply(GrayOperation.ADD_SATURATE, rhs)
        self.assertEqual(lhs.read_pixels()[:2], [255, 30])

        lhs.apply(GrayOperation.AND, rhs)
        self.assertEqual(lhs.read_pixels()[0], 10)

        lhs.invert()
        self.assertEqual(lhs.read_pixels()[0], 245)

    def test_every_grayscale_operation_dispatches(self):
        cases = [
            (GrayOperation.ADD_SATURATE, [255, 30, 150, 0]),
            (GrayOperation.ADD_WRAP, [4, 30, 150, 0]),
            (GrayOperation.DIFF_SATURATE, [240, 0, 50, 0]),
            (GrayOperation.DIFF_WRAP, [240, 246, 50, 0]),
            (GrayOperation.AVERAGE, [130, 15, 75, 0]),
            (GrayOperation.MINIMUM, [10, 10, 50, 0]),
            (GrayOperation.MAXIMUM, [250, 20, 100, 0]),
            (GrayOperation.HARMONIC_AVERAGE, [19, 13, 66, 0]),
            (GrayOperation.GEOMETRIC_AVERAGE, [50, 14, 70, 0]),
            (GrayOperation.AND, [10, 0, 32, 0]),
            (GrayOperation.OR, [250, 30, 118, 0]),
            (GrayOperation.XOR, [240, 30, 86, 0]),
        ]
        self.assertEqual(len(tuple(GrayOperation)), len(cases))

        for operation, expected in cases:
            lhs = Img256.from_pixels(4, 1, [250, 10, 100, 0])
            rhs = Img256.from_pixels(4, 1, [10, 20, 50, 0])
            lhs.apply(operation, rhs)
            self.assertEqual(lhs.read_pixels(), expected)

    def test_grayscale_thresholds_into_packed_binary_image(self):
        gray = Img256.from_pixels(8, 1, [0, 127, 128, 129, 255, 1, 2, 3])
        binary = gray.thresholded(128)

        self.assertEqual(binary.read_words(), [0b0001_1100])
        self.assertTrue(binary.bit(0, 2))
        self.assertFalse(binary.bit(0, 1))

    def test_frequency_transform_roundtrips_grayscale_image(self):
        source = Img256.from_pixels(
            4,
            4,
            [
                0, 17, 34, 51,
                68, 85, 102, 119,
                136, 153, 170, 187,
                204, 221, 238, 255,
            ],
        )

        frequency = source.fft()
        self.assertEqual(frequency.dimensions, source.dimensions)
        self.assertEqual(len(frequency), len(source))
        self.assertEqual(frequency.read_real()[0], 2040)
        self.assertTrue(all(abs(coefficient) <= 61440 for coefficient in frequency.read_imag()))

        reconstructed = Img256.from_inverse_fft(frequency)
        self.assertEqual(reconstructed.read_pixels(), source.read_pixels())

        incompatible = Freq256(2, 2)
        incompatible_work = Fft(2, 2)
        self.expect_error(
            IncompatibleDimensions(incompatible.dimensions, source.dimensions),
            lambda: incompatible_work.forward(incompatible, source),
        )

    def test_packed_binary_expands_into_grayscale_image(self):
        binary = ImgBw(40, 1)
        binary.replace_words([0xFFFF_FFFF, 0b0000_0001])

        gray = binary.to_gray()

        expected = [255] * 32 + [255] + [0] * 7
        self.assertEqual(gray.read_pixels(), expected)

    def test_histograms_and_ca_kernels_work(self):
        gray = Img256.from_pixels(4, 2, [0, 3, 3, 7, 7, 7, 9, 255])
        hist = gray.histogram()

        self.assertEqual(hist.size, 8)
        self.assertEqual(hist.count(0), 1)
        self.assertEqual(hist.count(3), 2)
        self.assertEqual(hist.count(7), 3)
        self.assertEqual(hist.count(255), 1)
        self.assertEqual(hist.counts()[7], 3)

        mask = Img256.from_pixels(4, 2, [3, 7, 7, 7, 7, 7, 7, 7])
        hist.apply(HistogramOperation.DIFF_SATURATE, mask.histogram())
        self.assertEqual(hist.size, 8)
        self.assertEqual(hist.count(3), 1)
        self.assertEqual(hist.count(7), 0)

        smooth_src = Img256.from_pixels(
            4,
            4,
            [9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11],
        )
        smoothed = smooth_src.histogram().convolved(Ca256([1, 2, 1], 4))

        self.assertEqual(smoothed.size, 16)
        self.assertEqual(smoothed.count(8), 1)
        self.assertEqual(smoothed.count(9), 4)
        self.assertEqual(smoothed.count(10), 6)
        self.assertEqual(smoothed.count(11), 4)
        self.assertEqual(smoothed.count(12), 1)

    def test_every_histogram_operation_dispatches(self):
        cases = [
            (HistogramOperation.ADD_SATURATE, [(1, 4), (2, 5), (3, 1), (4, 2)]),
            (HistogramOperation.DIFF_SATURATE, [(1, 2), (2, 0), (3, 1), (4, 0)]),
            (HistogramOperation.AND, [(1, 1), (2, 2), (3, 0), (4, 0)]),
            (HistogramOperation.OR, [(1, 3), (2, 3), (3, 1), (4, 2)]),
            (HistogramOperation.XOR, [(1, 2), (2, 1), (3, 1), (4, 2)]),
        ]
        self.assertEqual(len(tuple(HistogramOperation)), len(cases))

        for operation, expected_counts in cases:
            dst = Img256.from_pixels(6, 1, [1, 1, 1, 2, 2, 3]).histogram()
            src = Img256.from_pixels(6, 1, [1, 2, 2, 2, 4, 4]).histogram()
            dst.apply(operation, src)
            self.assertEqual(dst.size, 6)
            for bin, count in expected_counts:
                self.assertEqual(dst.count(bin), count)

        hist = Img256.from_pixels(4, 1, [1, 1, 1, 2]).histogram()
        hist.invert()
        self.assertEqual(hist.size, 4)
        self.assertEqual(hist.count(1), 0xFFFF_FFFC)
        hist.clear()
        self.assertEqual(hist.size, 0)

    def test_binary_operations_preserve_padding_contract(self):
        lhs = ImgBw(33, 1)
        rhs = ImgBw(33, 1)
        lhs.replace_words([0xAAAA_AAAA, 0xFFFF_FFFF])
        rhs.replace_words([0x5555_5555, 0xFFFF_FFFF])

        lhs.apply(BinaryOperation.XOR, rhs)
        self.assertEqual(lhs.read_words(), [0xFFFF_FFFF, 0])

        lhs.invert()
        self.assertEqual(lhs.read_words(), [0, 1])

    def test_every_binary_operation_dispatches(self):
        cases = [
            (BinaryOperation.AND, [0, 1]),
            (BinaryOperation.OR, [0xFFFF_FFFF, 1]),
            (BinaryOperation.XOR, [0xFFFF_FFFF, 0]),
        ]
        self.assertEqual(len(tuple(BinaryOperation)), len(cases))

        for operation, expected in cases:
            lhs = ImgBw(33, 1)
            rhs = ImgBw(33, 1)
            lhs.replace_words([0xAAAA_AAAA, 0xFFFF_FFFF])
            rhs.replace_words([0x5555_5555, 0xFFFF_FFFF])
            lhs.apply(operation, rhs)
            self.assertEqual(lhs.read_words(), expected)

    def test_morphology_uses_box_shape(self):
        src = ImgBw(5, 5)
        src.set_bit(2, 2)

        dst = src.dilated(ShapeBw.custom(3, 3, [0b111, 0b111, 0b111]))

        self.assertEqual(dst.read_words(), [0, 0b1110, 0b1110, 0b1110, 0])

    def test_morphology_uses_custom_shape_bw(self):
        src = ImgBw(5, 5)
        src.set_bit(2, 2)

        shape = ShapeBw.custom(3, 3, [0b010, 0b111, 0b010])
        dst = src.dilated(shape)

        self.assertEqual(dst.read_words(), [0, 0b00100, 0b01110, 0b00100, 0])

    def test_binary_segmentation_labels_components(self):
        src = ImgBw(3, 3)
        src.set_bit(0, 0)
        src.set_bit(1, 1)
        src.set_bit(2, 2)

        cross = src.segmented(SegConn.CROSS)
        square = src.segmented(SegConn.SQUARE)

        self.assertEqual(len(tuple(SegConn)), 2)
        self.assertEqual(cross.read_pixels(), [1, 0, 0, 0, 2, 0, 0, 0, 3])
        self.assertEqual(square.read_pixels(), [1, 0, 0, 0, 1, 0, 0, 0, 1])

    def test_kernels_filter256_images(self):
        src = Img256.from_pixels(5, 5, [16] * 25)
        dst = src.filtered(Kernel256.unit_sum(3, 3, [1, 2, 1, 2, 4, 2, 1, 2, 1], 16))

        self.assertEqual(dst.read_pixels()[2 * 5 + 2], 16)

    def test_custom_kernel256_filters_images(self):
        src = Img256.from_pixels(
            5,
            5,
            [
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                2,
                3,
                0,
                0,
                4,
                5,
                6,
                0,
                0,
                7,
                8,
                9,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
        )
        dst = src.filtered(Kernel256.unit_sum(3, 3, [1] * 9, 9))

        self.assertEqual(dst.read_pixels()[2 * 5 + 2], 5)

    def test_resample_and_crop_operate_on_images(self):
        from impro import Resampling
        src = Img256.from_pixels(2, 2, [10, 20, 30, 40])
        dst = src.resample(4, 4, Resampling.NEAREST)
        self.assertEqual(dst.cols, 4)
        self.assertEqual(dst.rows, 4)
        self.assertEqual(dst.read_pixels()[0], 10)

        kernel = Kernel256.unit_sum(3, 3, [1] * 9, 9)
        dst_k = src.resample_kernel(4, 4, kernel)
        self.assertEqual(dst_k.cols, 4)

        cropped = src.crop(4, 4, 1, 1, 255)
        self.assertEqual(cropped.cols, 4)
        self.assertEqual(cropped.read_pixels()[0], 255)

        src16 = Img16(2, 2)
        dst16 = src16.resample(4, 4, Resampling.NEAREST)
        self.assertEqual(dst16.cols, 4)

        dst16_k = src16.resample_kernel(4, 4, kernel)
        self.assertEqual(dst16_k.cols, 4)

        cropped16 = src16.crop(4, 4, 1, 1, 15)
        self.assertEqual(cropped16.cols, 4)

    def test_custom_nonlinear_kernel_dispatches_each_reducer(self):
        src = Img256.from_pixels(
            5,
            5,
            [
                0, 0, 0, 0, 0,
                0, 1, 2, 3, 0,
                0, 4, 5, 6, 0,
                0, 7, 8, 9, 0,
                0, 0, 0, 0, 0,
            ],
        )
        expected = {
            NonlinearOp.MAX: 9,
            NonlinearOp.MIN: 1,
            NonlinearOp.AVG: 5,
            NonlinearOp.HARM_AVG: 3,
            NonlinearOp.GEOM_AVG: 4,
            NonlinearOp.AND: 0,
            NonlinearOp.OR: 15,
            NonlinearOp.XOR: 1,
            NonlinearOp.MEDIAN: 5,
        }
        self.assertEqual(set(expected.keys()), set(NonlinearOp))

        for op, center in expected.items():
            kernel = Kernel256.nonlinear(3, 3, op)
            dst = src.filtered(kernel)
            self.assertEqual(dst.read_pixels()[2 * 5 + 2], center, op)

    def test_custom_nonlinear_kernel_supports_larger_windows(self):
        # 7x7 image with a 5x5 ramp 1..25 in the middle, zero border.
        pixels = [0] * 49
        for r in range(5):
            for c in range(5):
                pixels[(r + 1) * 7 + (c + 1)] = r * 5 + c + 1
        src = Img256.from_pixels(7, 7, pixels)

        max_kernel = Kernel256.nonlinear(5, 5, NonlinearOp.MAX)
        max_dst = src.filtered(max_kernel)
        self.assertEqual(max_dst.read_pixels()[3 * 7 + 3], 25)

        median_kernel = Kernel256.nonlinear(5, 5, NonlinearOp.MEDIAN)
        median_dst = src.filtered(median_kernel)
        self.assertEqual(median_dst.read_pixels()[3 * 7 + 3], 13)

    def test_custom_nonlinear_kernel_rejects_invalid_inputs(self):
        self.expect_error(
            InvalidKernel(
                f"rows must be in 1..={Kernel256.MAX_CUSTOM_NONLINEAR_ROWS}"
            ),
            lambda: Kernel256.nonlinear(0, 3, NonlinearOp.MAX),
        )
        self.expect_error(
            InvalidKernel(
                f"cols must be in 1..={Kernel256.MAX_CUSTOM_NONLINEAR_COLS}"
            ),
            lambda: Kernel256.nonlinear(
                3, Kernel256.MAX_CUSTOM_NONLINEAR_COLS + 1, NonlinearOp.MAX
            ),
        )
        self.expect_error(
            InvalidKernel("median requires an odd-sized window"),
            lambda: Kernel256.nonlinear(2, 3, NonlinearOp.MEDIAN),
        )

    def test_custom_shape_nonlinear_kernel_dispatches_supported_reducers(self):
        # Cross shape selects { 2, 4, 5, 6, 8 } from a 3x3 ramp { 1..=9 }.
        shape = [0, 1, 0, 1, 1, 1, 0, 1, 0]
        src = Img256.from_pixels(3, 3, list(range(1, 10)))
        expected = {
            NonlinearOp.MAX: 8,
            NonlinearOp.MIN: 2,
            NonlinearOp.AND: 0,
            NonlinearOp.OR: 15,
            NonlinearOp.XOR: 13,
        }
        for op, center in expected.items():
            kernel = Kernel256.nonlinear_shape(3, 3, shape, op)
            dst = src.filtered(kernel)
            self.assertEqual(dst.read_pixels()[1 * 3 + 1], center, f"op {op}")

    def test_custom_shape_nonlinear_kernel_rejects_invalid_inputs(self):
        cross = [0, 1, 0, 1, 1, 1, 0, 1, 0]
        self.expect_error(
            InvalidKernel(
                f"rows must be in 1..={Kernel256.MAX_CUSTOM_NONLINEAR_ROWS}"
            ),
            lambda: Kernel256.nonlinear_shape(0, 3, cross, NonlinearOp.MAX),
        )
        self.expect_error(
            InvalidKernel(
                f"cols must be in 1..={Kernel256.MAX_CUSTOM_NONLINEAR_COLS}"
            ),
            lambda: Kernel256.nonlinear_shape(
                3,
                Kernel256.MAX_CUSTOM_NONLINEAR_COLS + 1,
                cross,
                NonlinearOp.MAX,
            ),
        )
        self.expect_error(
            InvalidElementCount(9, 8),
            lambda: Kernel256.nonlinear_shape(3, 3, cross[:8], NonlinearOp.MAX),
        )
        for op in (
            NonlinearOp.AVG,
            NonlinearOp.HARM_AVG,
            NonlinearOp.GEOM_AVG,
            NonlinearOp.MEDIAN,
        ):
            self.expect_error(
                InvalidKernel(
                    "custom-shape nonlinear kernel supports only MAX/MIN/AND/OR/XOR"
                ),
                lambda op=op: Kernel256.nonlinear_shape(3, 3, cross, op),
            )
        self.expect_error(
            InvalidKernel(
                "custom-shape nonlinear weights must be 0 or 1"
            ),
            lambda: Kernel256.nonlinear_shape(
                3, 3, [0, 1, 0, 1, 2, 1, 0, 1, 0], NonlinearOp.MAX
            ),
        )
        self.expect_error(
            InvalidKernel(
                "custom-shape nonlinear kernel requires at least one active tap"
            ),
            lambda: Kernel256.nonlinear_shape(3, 3, [0] * 9, NonlinearOp.MAX),
        )

    def test_invalid_dimensions_throw_before_calling_c(self):
        self.expect_error(
            InvalidDimensions(ImageDimensions(0, 1)),
            lambda: Img256(0, 1),
        )
        self.expect_error(
            InvalidDimensions(ImageDimensions(1, 0)),
            lambda: ImgBw(1, 0),
        )
        self.expect_error(
            InvalidKernel("unit weights must sum to denominator"),
            lambda: Kernel256.unit_sum(3, 3, [1] * 9, 8),
        )
        self.expect_error(
            InvalidKernel("zero-sum weights must sum to zero"),
            lambda: Kernel256.zero_sum(3, 3, [1] * 9),
        )
        self.expect_error(
            InvalidShape("rows must be in 1..=16"),
            lambda: ShapeBw.custom(0, 3, [0, 0, 0]),
        )

    def test_python_validation_boundaries(self):
        gray = Img256.from_pixels(2, 1, [1, 2])
        self.expect_error(
            InvalidElementCount(2, 1),
            lambda: gray.replace_pixels([1]),
        )

        binary = ImgBw(33, 1)
        self.assertEqual(binary.stride, 2)
        self.assertEqual(binary.word_count, 2)
        self.expect_error(
            InvalidElementCount(2, 1),
            lambda: binary.replace_words([0]),
        )
        self.expect_error(
            IndexOutOfBounds(0, 33, binary.dimensions),
            lambda: binary.bit(0, 33),
        )
        self.expect_error(
            IndexOutOfBounds(1, 0, binary.dimensions),
            lambda: binary.set_bit(1, 0),
        )

        other_gray = Img256.from_pixels(1, 2, [1, 2])
        self.expect_error(
            IncompatibleDimensions(gray.dimensions, other_gray.dimensions),
            lambda: gray.apply(GrayOperation.ADD_WRAP, other_gray),
        )
        self.expect_error(
            IncompatibleDimensions(gray.dimensions, other_gray.dimensions),
            lambda: gray.threshold(ImgBw(1, 2), 1),
        )

        kernel = Kernel256.unit_sum(3, 3, [1, 2, 1, 2, 4, 2, 1, 2, 1], 16)
        self.expect_error(
            AliasingNotSupported("filter"),
            lambda: gray.filter(kernel, gray),
        )

        shape = ShapeBw.custom(3, 3, [0b111, 0b111, 0b111])
        self.expect_error(
            AliasingNotSupported("dilation"),
            lambda: binary.dilate_from(binary, shape),
        )

        self.expect_error(
            InvalidElementCount(9, 8),
            lambda: Kernel256.unit_sum(3, 3, [1] * 8, 8),
        )
        self.expect_error(
            InvalidKernel("denominator must be greater than zero"),
            lambda: Kernel256.unit_sum(1, 1, [1], 0),
        )
        self.expect_error(
            InvalidElementCount(3, 2),
            lambda: ShapeBw.custom(3, 3, [0, 0]),
        )


if __name__ == "__main__":
    unittest.main()
