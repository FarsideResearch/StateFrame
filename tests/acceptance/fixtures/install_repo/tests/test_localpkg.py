import unittest


class InstallTest(unittest.TestCase):
    def test_local_package_available(self):
        import localpkg

        self.assertEqual(localpkg.VALUE, "installed")

    def test_app_uses_the_local_package(self):
        import app
        import localpkg

        self.assertEqual(app.VALUE, localpkg.VALUE)
