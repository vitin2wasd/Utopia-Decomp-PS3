# Sonic Utopia PS3 port (PSL1GHT homebrew)
.SUFFIXES:

ifeq ($(strip $(PSL1GHT)),)
$(error "Please set PSL1GHT in your environment. export PSL1GHT=<path>")
endif

include $(PSL1GHT)/ppu_rules

TARGET      :=  sutopia-ps3
BUILD       :=  build
SOURCES     :=  source
DATA        :=  data
SHADERS     :=  shaders
INCLUDES    :=  include

TITLE       :=  Sonic Utopia PS3
APPID       :=  SUTOPIA01
CONTENTID   :=  UP0001-$(APPID)_00-0000000000000000
ICON0       :=  ICON0.PNG
PKGFILES    :=  release

CFLAGS      =   -O2 -Wall -mcpu=cell $(MACHDEP) $(INCLUDE)
CXXFLAGS    =   $(CFLAGS)
LDFLAGS     =   $(MACHDEP) -Wl,-Map,$(notdir $@).map

LIBS        :=  -lrsxcgc -lsimdmath -lrsx -lgcm_sys -lio -lsysutil -lrt -llv2 -lm
LIBDIRS     :=  $(PORTLIBS)

ifneq ($(BUILD),$(notdir $(CURDIR)))

export OUTPUT   :=  $(CURDIR)/$(TARGET)
export VPATH    :=  $(foreach dir,$(SOURCES),$(CURDIR)/$(dir)) \
                    $(foreach dir,$(DATA),$(CURDIR)/$(dir)) \
                    $(foreach dir,$(SHADERS),$(CURDIR)/$(dir))
export DEPSDIR  :=  $(CURDIR)/$(BUILD)
export BUILDDIR :=  $(CURDIR)/$(BUILD)

CFILES      :=  $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.c)))
CPPFILES    :=  $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.cpp)))
sFILES      :=  $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.s)))
SFILES      :=  $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.S)))
VCGFILES    :=  $(foreach dir,$(SHADERS),$(notdir $(wildcard $(dir)/*.vcg)))
FCGFILES    :=  $(foreach dir,$(SHADERS),$(notdir $(wildcard $(dir)/*.fcg)))

# shader sources are linked in as text and compiled by librsxcgc at run time
export OFILES := $(addsuffix .o,$(VCGFILES)) $(addsuffix .o,$(FCGFILES)) \
                 $(CPPFILES:.cpp=.o) $(CFILES:.c=.o) \
                 $(sFILES:.s=.o) $(SFILES:.S=.o)

ifeq ($(strip $(CPPFILES)),)
    export LD := $(CC)
else
    export LD := $(CXX)
endif

export INCLUDE := $(foreach dir,$(INCLUDES), -I$(CURDIR)/$(dir)) \
                  $(foreach dir,$(LIBDIRS),-I$(dir)/include) \
                  $(LIBPSL1GHT_INC) \
                  -I$(CURDIR)/$(BUILD)

export LIBPATHS := $(foreach dir,$(LIBDIRS),-L$(dir)/lib) \
                   $(LIBPSL1GHT_LIB)

export OUTPUT := $(CURDIR)/$(TARGET)
.PHONY: $(BUILD) clean pkg

$(BUILD):
	@[ -d $@ ] || mkdir -p $@
	@$(MAKE) --no-print-directory -C $(BUILD) -f $(CURDIR)/Makefile

clean:
	@echo clean ...
	@rm -fr $(BUILD) $(OUTPUT).elf $(OUTPUT).self $(OUTPUT).fake.self $(OUTPUT).pkg $(OUTPUT).gnpdrm.pkg

run:
	ps3load $(OUTPUT).self

pkg: $(BUILD)
	@$(MAKE) --no-print-directory -C $(BUILD) -f $(CURDIR)/Makefile $(OUTPUT).pkg PKGFILES="$(abspath $(PKGFILES))" ICON0="$(abspath ICON0.PNG)"

else

DEPENDS := $(OFILES:.o=.d)

$(OUTPUT).self: $(OUTPUT).elf
$(OUTPUT).elf: $(OFILES)

%.vcg.o : %.vcg
	@echo $(notdir $<)
	@$(bin2o)

%.fcg.o : %.fcg
	@echo $(notdir $<)
	@$(bin2o)

-include $(DEPENDS)

endif
